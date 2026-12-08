#include "common.h"
#include "scene.h"

#include "config.h"

#include "textures.h"

#include <fast_obj.h>
#include <cgltf.h>
#include <meshoptimizer.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <memory>

const float kOmmSubdivisionScale = 3.f;
const uint32_t kOmmSubdivisionLevel = 6;
const float kShadowLodError = 3e-3f;

static void appendMeshlet(Geometry& result, const meshopt_Meshlet& meshlet, const std::vector<vec3>& vertices, const std::vector<unsigned int>& meshlet_vertices, const std::vector<unsigned char>& meshlet_triangles, uint32_t baseVertex, bool lodRT)
{
	size_t dataOffset = result.meshletdata.size();

	unsigned int minVertex = ~0u, maxVertex = 0;
	for (unsigned int i = 0; i < meshlet.vertex_count; ++i)
	{
		minVertex = std::min(meshlet_vertices[meshlet.vertex_offset + i], minVertex);
		maxVertex = std::max(meshlet_vertices[meshlet.vertex_offset + i], maxVertex);
	}

	bool shortRefs = maxVertex - minVertex < (1 << 16);

	for (unsigned int i = 0; i < meshlet.vertex_count; ++i)
	{
		unsigned int ref = meshlet_vertices[meshlet.vertex_offset + i] - minVertex;
		if (shortRefs && i % 2)
			result.meshletdata.back() |= ref << 16;
		else
			result.meshletdata.push_back(ref);
	}

	const unsigned int* indexGroups = reinterpret_cast<const unsigned int*>(&meshlet_triangles[0] + meshlet.triangle_offset);
	unsigned int indexGroupCount = (meshlet.triangle_count * 3 + 3) / 4;

	for (unsigned int i = 0; i < indexGroupCount; ++i)
		result.meshletdata.push_back(indexGroups[i]);

	if (lodRT)
	{
		for (unsigned int i = 0; i < meshlet.vertex_count; ++i)
		{
			unsigned int vtx = meshlet_vertices[meshlet.vertex_offset + i];

			unsigned short hx = meshopt_quantizeHalf(vertices[vtx].x);
			unsigned short hy = meshopt_quantizeHalf(vertices[vtx].y);
			unsigned short hz = meshopt_quantizeHalf(vertices[vtx].z);

			result.meshletvtx0.push_back(hx);
			result.meshletvtx0.push_back(hy);
			result.meshletvtx0.push_back(hz);
			result.meshletvtx0.push_back(0);
		}
	}

	meshopt_Bounds bounds = meshopt_computeMeshletBounds(&meshlet_vertices[meshlet.vertex_offset], &meshlet_triangles[meshlet.triangle_offset], meshlet.triangle_count, &vertices[0].x, vertices.size(), sizeof(vec3));

	Meshlet m = {};
	m.dataOffset = uint32_t(dataOffset);
	m.baseVertex = baseVertex + minVertex;
	m.triangleCount = meshlet.triangle_count;
	m.vertexCount = meshlet.vertex_count;
	m.shortRefs = shortRefs;

	m.center[0] = meshopt_quantizeHalf(bounds.center[0]);
	m.center[1] = meshopt_quantizeHalf(bounds.center[1]);
	m.center[2] = meshopt_quantizeHalf(bounds.center[2]);
	m.radius = meshopt_quantizeHalf(bounds.radius);
	m.cone_axis[0] = bounds.cone_axis_s8[0];
	m.cone_axis[1] = bounds.cone_axis_s8[1];
	m.cone_axis[2] = bounds.cone_axis_s8[2];
	m.cone_cutoff = bounds.cone_cutoff_s8;

	result.meshlets.push_back(m);
}

static size_t appendMeshlets(Geometry& result, const std::vector<vec3>& vertices, const uint32_t* indices, size_t indexCount, uint32_t baseVertex, bool lodRT)
{
	const size_t max_vertices = MESH_MAXVTX;
	const size_t min_triangles = MESH_MAXTRI / 4;
	const size_t max_triangles = MESH_MAXTRI;
	const float cone_weight = MESHLET_CONE_WEIGHT;
	const float fill_weight = MESHLET_FILL_WEIGHT;

	std::vector<meshopt_Meshlet> meshlets(meshopt_buildMeshletsBound(indexCount, max_vertices, min_triangles));
	std::vector<unsigned int> meshlet_vertices(indexCount);
	std::vector<unsigned char> meshlet_triangles(indexCount);

	if (lodRT)
		meshlets.resize(meshopt_buildMeshletsSpatial(meshlets.data(), meshlet_vertices.data(), meshlet_triangles.data(), indices, indexCount, &vertices[0].x, vertices.size(), sizeof(vec3), max_vertices, min_triangles, max_triangles, fill_weight));
	else
		meshlets.resize(meshopt_buildMeshlets(meshlets.data(), meshlet_vertices.data(), meshlet_triangles.data(), indices, indexCount, &vertices[0].x, vertices.size(), sizeof(vec3), max_vertices, max_triangles, cone_weight));

	for (auto& meshlet : meshlets)
	{
		meshopt_optimizeMeshletLevel(&meshlet_vertices[meshlet.vertex_offset], meshlet.vertex_count, &meshlet_triangles[meshlet.triangle_offset], meshlet.triangle_count, 1);

		appendMeshlet(result, meshlet, vertices, meshlet_vertices, meshlet_triangles, baseVertex, lodRT);
	}

	return meshlets.size();
}

static bool loadObj(std::vector<Vertex>& vertices, const char* path)
{
	fastObjMesh* obj = fast_obj_read(path);
	if (!obj)
		return false;

	size_t index_count = 0;

	for (unsigned int i = 0; i < obj->face_count; ++i)
		index_count += 3 * (obj->face_vertices[i] - 2);

	vertices.resize(index_count);

	size_t vertex_offset = 0;
	size_t index_offset = 0;

	for (unsigned int i = 0; i < obj->face_count; ++i)
	{
		for (unsigned int j = 0; j < obj->face_vertices[i]; ++j)
		{
			fastObjIndex gi = obj->indices[index_offset + j];

			// triangulate polygon on the fly; offset-3 is always the first polygon vertex
			if (j >= 3)
			{
				vertices[vertex_offset + 0] = vertices[vertex_offset - 3];
				vertices[vertex_offset + 1] = vertices[vertex_offset - 1];
				vertex_offset += 2;
			}

			Vertex& v = vertices[vertex_offset++];

			v.vx = meshopt_quantizeHalf(obj->positions[gi.p * 3 + 0]);
			v.vy = meshopt_quantizeHalf(obj->positions[gi.p * 3 + 1]);
			v.vz = meshopt_quantizeHalf(obj->positions[gi.p * 3 + 2]);
			v.tp = 0;
			v.np = (meshopt_quantizeSnorm(obj->normals[gi.n * 3 + 0], 10) + 511) |
			       (meshopt_quantizeSnorm(obj->normals[gi.n * 3 + 1], 10) + 511) << 10 |
			       (meshopt_quantizeSnorm(obj->normals[gi.n * 3 + 2], 10) + 511) << 20;
			v.tu = meshopt_quantizeHalf(obj->texcoords[gi.t * 2 + 0]);
			v.tv = meshopt_quantizeHalf(obj->texcoords[gi.t * 2 + 1]);
		}

		index_offset += obj->face_vertices[i];
	}

	assert(vertex_offset == index_count);

	fast_obj_destroy(obj);

	return true;
}

static void appendMesh(Geometry& result, std::vector<Vertex>& vertices, std::vector<uint32_t>& indices, float maxScale, bool clrt)
{
	indices.resize(meshopt_filterIndexBuffer(indices.data(), indices.data(), indices.size(), &vertices[0].vx, vertices.size(), sizeof(uint16_t) * 3, sizeof(Vertex)));

	std::vector<uint32_t> remap(vertices.size());
	size_t uniqueVertices = meshopt_generateVertexRemap(remap.data(), indices.data(), indices.size(), vertices.data(), vertices.size(), sizeof(Vertex));

	meshopt_remapVertexBuffer(vertices.data(), vertices.data(), vertices.size(), sizeof(Vertex), remap.data());
	meshopt_remapIndexBuffer(indices.data(), indices.data(), indices.size(), remap.data());

	vertices.resize(uniqueVertices);

	meshopt_optimizeVertexCache(indices.data(), indices.data(), indices.size(), vertices.size());

	meshopt_optimizeVertexFetch(vertices.data(), indices.data(), indices.size(), vertices.data(), vertices.size(), sizeof(Vertex));

	Mesh mesh = {};

	mesh.vertexOffset = uint32_t(result.vertices.size());
	mesh.vertexCount = uint32_t(vertices.size());

	result.vertices.insert(result.vertices.end(), vertices.begin(), vertices.end());

	std::vector<vec3> positions(vertices.size());
	for (size_t i = 0; i < vertices.size(); ++i)
	{
		Vertex& v = vertices[i];
		positions[i] = vec3(meshopt_dequantizeHalf(v.vx), meshopt_dequantizeHalf(v.vy), meshopt_dequantizeHalf(v.vz));
	}

	std::vector<vec3> normals(vertices.size());
	for (size_t i = 0; i < vertices.size(); ++i)
	{
		Vertex& v = vertices[i];
		normals[i] = vec3((v.np & 1023) / 511.f - 1.f, ((v.np >> 10) & 1023) / 511.f - 1.f, ((v.np >> 20) & 1023) / 511.f - 1.f);
	}

	vec3 center = vec3(0);

	for (auto& v : positions)
		center += v;

	center /= float(vertices.size());

	float radius = 0;

	for (auto& v : positions)
		radius = std::max(radius, distance(center, v));

	mesh.center = center;
	mesh.radius = radius;

	float lodScale = meshopt_simplifyScale(&positions[0].x, vertices.size(), sizeof(vec3));

	std::vector<uint32_t> lodIndices = indices;
	float lodError = 0.f;

	float normalWeights[3] = { 1.f, 1.f, 1.f };

	while (mesh.lodCount < COUNTOF(mesh.lods))
	{
		MeshLod& lod = mesh.lods[mesh.lodCount++];

		lod.indexOffset = uint32_t(result.indices.size());
		lod.indexCount = uint32_t(lodIndices.size());

		result.indices.insert(result.indices.end(), lodIndices.begin(), lodIndices.end());

		lod.error = lodError * lodScale;

		if (mesh.lodCount < COUNTOF(mesh.lods))
		{
			// note: we're using the same value for all LODs; if this changes, we need to remove/change 85% exit criteria below
			const float maxError = 1e-1f;
			const unsigned int options = meshopt_SimplifySparse | meshopt_SimplifyErrorClamped;

			size_t nextIndicesTarget = (size_t(double(lodIndices.size()) * 0.6) / 3) * 3;
			float nextError = 0.f;
			size_t nextIndices = meshopt_simplifyWithAttributes(lodIndices.data(), lodIndices.data(), lodIndices.size(), &positions[0].x, vertices.size(), sizeof(vec3), &normals[0].x, sizeof(vec3), normalWeights, 3, NULL, nextIndicesTarget, maxError, options, &nextError);
			assert(nextIndices <= lodIndices.size());

			// we've reached the error bound
			if (nextIndices == lodIndices.size() || nextIndices == 0)
				break;

			// while we could keep this LOD, it's too close to the last one (and it can't go below that due to constant error bound above)
			if (nextIndices >= size_t(double(lodIndices.size()) * 0.85))
				break;

			lodIndices.resize(nextIndices);
			lodError = std::max(lodError * 1.5f, nextError); // important! since we start from last LOD, we need to accumulate the error

			meshopt_optimizeVertexCache(lodIndices.data(), lodIndices.data(), lodIndices.size(), vertices.size());
		}
	}

	for (uint32_t i = 0; i < mesh.lodCount; ++i)
		if (mesh.lods[i].error * maxScale < kShadowLodError)
			mesh.lodRT = i;

	for (uint32_t i = 0; i < mesh.lodCount; ++i)
	{
		MeshLod& lod = mesh.lods[i];

		lod.meshletOffset = uint32_t(result.meshlets.size());
		lod.meshletCount = uint32_t(appendMeshlets(result, positions, result.indices.data() + lod.indexOffset, lod.indexCount, mesh.vertexOffset, clrt && i == mesh.lodRT));
	}

	result.meshes.push_back(mesh);
}

bool loadMesh(Geometry& geometry, const char* path, bool clrt)
{
	std::vector<Vertex> vertices;
	if (!loadObj(vertices, path))
		return false;

	std::vector<uint32_t> indices(vertices.size());
	for (size_t i = 0; i < indices.size(); ++i)
		indices[i] = uint32_t(i);

	appendMesh(geometry, vertices, indices, 1.f, clrt);
	return true;
}

static void decomposeTransform(float translation[3], float rotation[4], float scale[3], const float* transform)
{
	float m[4][4] = {};
	memcpy(m, transform, 16 * sizeof(float));

	// extract translation from last row
	translation[0] = m[3][0];
	translation[1] = m[3][1];
	translation[2] = m[3][2];

	// compute determinant to determine handedness
	float det =
	    m[0][0] * (m[1][1] * m[2][2] - m[2][1] * m[1][2]) -
	    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
	    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

	float sign = (det < 0.f) ? -1.f : 1.f;

	// recover scale from axis lengths
	scale[0] = sqrtf(m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2]) * sign;
	scale[1] = sqrtf(m[1][0] * m[1][0] + m[1][1] * m[1][1] + m[1][2] * m[1][2]) * sign;
	scale[2] = sqrtf(m[2][0] * m[2][0] + m[2][1] * m[2][1] + m[2][2] * m[2][2]) * sign;

	// normalize axes to get a pure rotation matrix
	float rsx = (scale[0] == 0.f) ? 0.f : 1.f / scale[0];
	float rsy = (scale[1] == 0.f) ? 0.f : 1.f / scale[1];
	float rsz = (scale[2] == 0.f) ? 0.f : 1.f / scale[2];

	float r00 = m[0][0] * rsx, r10 = m[1][0] * rsy, r20 = m[2][0] * rsz;
	float r01 = m[0][1] * rsx, r11 = m[1][1] * rsy, r21 = m[2][1] * rsz;
	float r02 = m[0][2] * rsx, r12 = m[1][2] * rsy, r22 = m[2][2] * rsz;

	// "branchless" version of Mike Day's matrix to quaternion conversion
	int qc = r22 < 0 ? (r00 > r11 ? 0 : 1) : (r00 < -r11 ? 2 : 3);
	float qs1 = qc & 2 ? -1.f : 1.f;
	float qs2 = qc & 1 ? -1.f : 1.f;
	float qs3 = (qc - 1) & 2 ? -1.f : 1.f;

	float qt = 1.f - qs3 * r00 - qs2 * r11 - qs1 * r22;
	float qs = 0.5f / sqrtf(qt);

	rotation[qc ^ 0] = qs * qt;
	rotation[qc ^ 1] = qs * (r01 + qs1 * r10);
	rotation[qc ^ 2] = qs * (r20 + qs2 * r02);
	rotation[qc ^ 3] = qs * (r12 + qs3 * r21);
}

static void loadVertices(std::vector<Vertex>& vertices, const cgltf_primitive& prim)
{
	size_t vertexCount = vertices.size();
	std::vector<float> scratch(vertexCount * 4);

	if (const cgltf_accessor* pos = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0))
	{
		assert(cgltf_num_components(pos->type) == 3);
		cgltf_accessor_unpack_floats(pos, scratch.data(), vertexCount * 3);

		for (size_t j = 0; j < vertexCount; ++j)
		{
			vertices[j].vx = meshopt_quantizeHalf(scratch[j * 3 + 0]);
			vertices[j].vy = meshopt_quantizeHalf(scratch[j * 3 + 1]);
			vertices[j].vz = meshopt_quantizeHalf(scratch[j * 3 + 2]);
		}
	}

	if (const cgltf_accessor* nrm = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0))
	{
		assert(cgltf_num_components(nrm->type) == 3);
		cgltf_accessor_unpack_floats(nrm, scratch.data(), vertexCount * 3);

		for (size_t j = 0; j < vertexCount; ++j)
		{
			float nx = scratch[j * 3 + 0], ny = scratch[j * 3 + 1], nz = scratch[j * 3 + 2];

			vertices[j].np = (meshopt_quantizeSnorm(nx, 10) + 511) |
			                 (meshopt_quantizeSnorm(ny, 10) + 511) << 10 |
			                 (meshopt_quantizeSnorm(nz, 10) + 511) << 20;
		}
	}

	if (const cgltf_accessor* tan = cgltf_find_accessor(&prim, cgltf_attribute_type_tangent, 0))
	{
		assert(cgltf_num_components(tan->type) == 4);
		cgltf_accessor_unpack_floats(tan, scratch.data(), vertexCount * 4);

		for (size_t j = 0; j < vertexCount; ++j)
		{
			float tx = scratch[j * 4 + 0], ty = scratch[j * 4 + 1], tz = scratch[j * 4 + 2];
			float tsum = fabsf(tx) + fabsf(ty) + fabsf(tz);
			float tu = tz >= 0 ? tx / tsum : (1 - fabsf(ty / tsum)) * (tx >= 0 ? 1 : -1);
			float tv = tz >= 0 ? ty / tsum : (1 - fabsf(tx / tsum)) * (ty >= 0 ? 1 : -1);

			vertices[j].tp = (meshopt_quantizeSnorm(tu, 8) + 127) | (meshopt_quantizeSnorm(tv, 8) + 127) << 8;
			vertices[j].np |= (scratch[j * 4 + 3] >= 0 ? 0 : 1) << 30;
		}
	}

	if (const cgltf_accessor* tex = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 0))
	{
		assert(cgltf_num_components(tex->type) == 2);
		cgltf_accessor_unpack_floats(tex, scratch.data(), vertexCount * 2);

		for (size_t j = 0; j < vertexCount; ++j)
		{
			vertices[j].tu = meshopt_quantizeHalf(scratch[j * 2 + 0]);
			vertices[j].tv = meshopt_quantizeHalf(scratch[j * 2 + 1]);
		}
	}
}

static cgltf_result decompressMeshopt(cgltf_data* data)
{
	for (size_t i = 0; i < data->buffer_views_count; ++i)
	{
		if (!data->buffer_views[i].has_meshopt_compression)
			continue;
		cgltf_meshopt_compression* mc = &data->buffer_views[i].meshopt_compression;

		const unsigned char* source = static_cast<const unsigned char*>(mc->buffer->data);
		if (!source)
			return cgltf_result_invalid_gltf;
		source += mc->offset;

		void* result = malloc(mc->count * mc->stride);
		if (!result)
			return cgltf_result_out_of_memory;

		data->buffer_views[i].data = result;

		int rc = -1;

		switch (mc->mode)
		{
		case cgltf_meshopt_compression_mode_attributes:
			rc = meshopt_decodeVertexBuffer(result, mc->count, mc->stride, source, mc->size);
			break;

		case cgltf_meshopt_compression_mode_triangles:
			rc = meshopt_decodeIndexBuffer(result, mc->count, mc->stride, source, mc->size);
			break;

		case cgltf_meshopt_compression_mode_indices:
			rc = meshopt_decodeIndexSequence(result, mc->count, mc->stride, source, mc->size);
			break;

		default:
			return cgltf_result_invalid_gltf;
		}

		if (rc != 0)
			return cgltf_result_io_error;

		switch (mc->filter)
		{
		case cgltf_meshopt_compression_filter_octahedral:
			meshopt_decodeFilterOct(result, mc->count, mc->stride);
			break;

		case cgltf_meshopt_compression_filter_quaternion:
			meshopt_decodeFilterQuat(result, mc->count, mc->stride);
			break;

		case cgltf_meshopt_compression_filter_exponential:
			meshopt_decodeFilterExp(result, mc->count, mc->stride);
			break;

		case cgltf_meshopt_compression_filter_color:
			meshopt_decodeFilterColor(result, mc->count, mc->stride);
			break;

		default:
			break;
		}
	}

	return cgltf_result_success;
}

bool loadScene(Geometry& geometry, std::vector<Material>& materials, std::vector<MeshDraw>& draws, std::vector<Light>& lights, std::vector<std::string>& texturePaths, std::vector<Animation>& animations, std::vector<Keyframe>& keyframes, Camera& camera, vec3& sunDirection, const char* path, bool clrt)
{
	clock_t timer = clock();

	cgltf_options options = {};
	cgltf_data* data = NULL;
	cgltf_result res = cgltf_parse_file(&options, path, &data);
	if (res != cgltf_result_success)
		return false;

	std::unique_ptr<cgltf_data, void (*)(cgltf_data*)> dataPtr(data, &cgltf_free);

	res = cgltf_load_buffers(&options, data, path);
	if (res != cgltf_result_success)
		return false;

	res = cgltf_validate(data);
	if (res != cgltf_result_success)
		return false;

	res = decompressMeshopt(data);
	if (res != cgltf_result_success)
		return false;

	std::vector<std::pair<unsigned int, unsigned int>> primitives;
	std::vector<cgltf_material*> primitiveMaterials;

	size_t firstMeshOffset = geometry.meshes.size();

	std::vector<float> meshScale(data->meshes_count, 1.f);

	for (size_t i = 0; i < data->nodes_count; ++i)
	{
		const cgltf_node* node = &data->nodes[i];

		if (!node->mesh)
			continue;

		float xf[16];
		cgltf_node_transform_world(node, xf);

		float det = xf[0] * (xf[5] * xf[10] - xf[9] * xf[6]) - xf[1] * (xf[4] * xf[10] - xf[6] * xf[8]) + xf[2] * (xf[4] * xf[9] - xf[5] * xf[8]);
		float scale = cbrtf(det);

		size_t meshIndex = cgltf_mesh_index(data, node->mesh);
		meshScale[meshIndex] = std::max(meshScale[meshIndex], fabsf(scale));
	}

	for (size_t i = 0; i < data->meshes_count; ++i)
	{
		const cgltf_mesh& mesh = data->meshes[i];

		size_t meshOffset = geometry.meshes.size();

		for (size_t pi = 0; pi < mesh.primitives_count; ++pi)
		{
			const cgltf_primitive& prim = mesh.primitives[pi];
			if (prim.type != cgltf_primitive_type_triangles || !prim.indices)
				continue;

			std::vector<Vertex> vertices(prim.attributes[0].data->count);
			loadVertices(vertices, prim);

			std::vector<uint32_t> indices(prim.indices->count);
			cgltf_accessor_unpack_indices(prim.indices, indices.data(), 4, indices.size());

			appendMesh(geometry, vertices, indices, meshScale[i], clrt);
			primitiveMaterials.push_back(prim.material);
		}

		primitives.push_back(std::make_pair(unsigned(meshOffset), unsigned(geometry.meshes.size() - meshOffset)));
	}

	assert(primitiveMaterials.size() + firstMeshOffset == geometry.meshes.size());

	std::vector<int> nodeDraws(data->nodes_count, -1);  // for animations
	std::vector<int> nodeLights(data->nodes_count, -1); // for animations

	size_t materialOffset = materials.size();
	assert(materialOffset > 0); // index 0 = dummy materials

	for (size_t i = 0; i < data->nodes_count; ++i)
	{
		const cgltf_node* node = &data->nodes[i];

		if (node->mesh)
		{
			float matrix[16];
			cgltf_node_transform_world(node, matrix);

			float translation[3];
			float rotation[4];
			float scale[3];
			decomposeTransform(translation, rotation, scale, matrix);

			// TODO: better warnings for non-uniform or negative scale

			std::pair<unsigned int, unsigned int> range = primitives[cgltf_mesh_index(data, node->mesh)];

			for (unsigned int j = 0; j < range.second; ++j)
			{
				MeshDraw draw = {};
				draw.position = vec3(translation[0], translation[1], translation[2]);
				draw.scale = cbrtf(scale[0] * scale[1] * scale[2]);
				draw.orientation = quat(rotation[0], rotation[1], rotation[2], rotation[3]);
				draw.meshIndex = range.first + j;

				cgltf_material* material = primitiveMaterials[range.first + j - firstMeshOffset];

				draw.materialIndex = material ? materialOffset + int(cgltf_material_index(data, material)) : 0;

				if (material && material->alpha_mode != cgltf_alpha_mode_opaque)
					draw.postPass = 1;

				if (material && material->has_transmission)
					draw.postPass = 2;

				nodeDraws[i] = int(draws.size());

				draws.push_back(draw);
			}
		}

		if (node->camera)
		{
			float matrix[16];
			cgltf_node_transform_world(node, matrix);

			float translation[3];
			float rotation[4];
			float scale[3];
			decomposeTransform(translation, rotation, scale, matrix);

			assert(node->camera->type == cgltf_camera_type_perspective);

			camera.position = vec3(translation[0], translation[1], translation[2]);
			camera.orientation = quat(rotation[0], rotation[1], rotation[2], rotation[3]);
			camera.fovY = node->camera->data.perspective.yfov;
		}

		if (node->light && node->light->type == cgltf_light_type_directional)
		{
			float matrix[16];
			cgltf_node_transform_world(node, matrix);

			sunDirection = vec3(matrix[8], matrix[9], matrix[10]);
		}

		if (node->light && node->light->type == cgltf_light_type_point)
		{
			float matrix[16];
			cgltf_node_transform_world(node, matrix);

			Light light = {};
			light.position = vec3(matrix[12], matrix[13], matrix[14]);
			light.range = node->light->range > 0 ? node->light->range : 1e2f;
			light.color = vec3(node->light->color[0], node->light->color[1], node->light->color[2]);
			light.intensity = node->light->intensity;

			nodeLights[i] = int(lights.size());
			lights.push_back(light);
		}
	}

	int textureOffset = 1 + int(texturePaths.size());

	for (size_t i = 0; i < data->materials_count; ++i)
	{
		cgltf_material* material = &data->materials[i];
		Material mat = {};

		mat.diffuseFactor = vec4(1);

		if (material->has_pbr_specular_glossiness)
		{
			if (material->pbr_specular_glossiness.diffuse_texture.texture)
				mat.albedoTexture = textureOffset + int(cgltf_texture_index(data, material->pbr_specular_glossiness.diffuse_texture.texture));

			mat.diffuseFactor = vec4(material->pbr_specular_glossiness.diffuse_factor[0], material->pbr_specular_glossiness.diffuse_factor[1], material->pbr_specular_glossiness.diffuse_factor[2], material->pbr_specular_glossiness.diffuse_factor[3]);

			if (material->pbr_specular_glossiness.specular_glossiness_texture.texture)
				mat.specularTexture = textureOffset + int(cgltf_texture_index(data, material->pbr_specular_glossiness.specular_glossiness_texture.texture));

			mat.specularFactor = vec4(material->pbr_specular_glossiness.specular_factor[0], material->pbr_specular_glossiness.specular_factor[1], material->pbr_specular_glossiness.specular_factor[2], material->pbr_specular_glossiness.glossiness_factor);
		}
		else if (material->has_pbr_metallic_roughness)
		{
			if (material->pbr_metallic_roughness.base_color_texture.texture)
				mat.albedoTexture = textureOffset + int(cgltf_texture_index(data, material->pbr_metallic_roughness.base_color_texture.texture));

			mat.diffuseFactor = vec4(material->pbr_metallic_roughness.base_color_factor[0], material->pbr_metallic_roughness.base_color_factor[1], material->pbr_metallic_roughness.base_color_factor[2], material->pbr_metallic_roughness.base_color_factor[3]);

			if (material->pbr_metallic_roughness.metallic_roughness_texture.texture)
				mat.specularTexture = textureOffset + int(cgltf_texture_index(data, material->pbr_metallic_roughness.metallic_roughness_texture.texture));

			mat.specularFactor = vec4(1, 1, 1, 1 - material->pbr_metallic_roughness.roughness_factor);
		}

		if (material->normal_texture.texture)
			mat.normalTexture = textureOffset + int(cgltf_texture_index(data, material->normal_texture.texture));

		if (material->emissive_texture.texture)
			mat.emissiveTexture = textureOffset + int(cgltf_texture_index(data, material->emissive_texture.texture));

		mat.emissiveFactor = vec3(material->emissive_factor[0], material->emissive_factor[1], material->emissive_factor[2]);

		materials.push_back(mat);
	}

	for (size_t i = 0; i < data->textures_count; ++i)
	{
		cgltf_texture* texture = &data->textures[i];
		assert(texture->image);

		cgltf_image* image = texture->image;
		assert(image->uri);

		std::string ipath = path;
		std::string::size_type pos = ipath.find_last_of("/\\");
		if (pos == std::string::npos)
			ipath = "";
		else
			ipath = ipath.substr(0, pos + 1);

		std::string uri = image->uri;
		uri.resize(cgltf_decode_uri(&uri[0]));

		std::string::size_type dot = uri.find_last_of('.');
		if (dot != std::string::npos)
			uri.replace(dot, uri.size() - dot, ".dds");

		texturePaths.push_back(ipath + uri);
	}

	std::vector<cgltf_animation_sampler*> samplersT(data->nodes_count);
	std::vector<cgltf_animation_sampler*> samplersR(data->nodes_count);
	std::vector<cgltf_animation_sampler*> samplersS(data->nodes_count);

	for (size_t i = 0; i < data->animations_count; ++i)
	{
		cgltf_animation* anim = &data->animations[i];

		for (size_t j = 0; j < anim->channels_count; ++j)
		{
			cgltf_animation_channel* channel = &anim->channels[j];
			cgltf_animation_sampler* sampler = channel->sampler;

			if (!channel->target_node)
				continue;

			if (channel->target_path == cgltf_animation_path_type_translation)
				samplersT[cgltf_node_index(data, channel->target_node)] = sampler;
			else if (channel->target_path == cgltf_animation_path_type_rotation)
				samplersR[cgltf_node_index(data, channel->target_node)] = sampler;
			else if (channel->target_path == cgltf_animation_path_type_scale)
				samplersS[cgltf_node_index(data, channel->target_node)] = sampler;
		}
	}

	for (size_t i = 0; i < data->nodes_count; ++i)
	{
		if (!samplersR[i] && !samplersT[i] && !samplersS[i])
			continue;

		if (nodeDraws[i] == -1 && nodeLights[i] == -1)
		{
			fprintf(stderr, "Warning: skipping animation for node %d without draw or light\n", int(i));
			continue;
		}

		cgltf_accessor* input = 0;
		if (samplersT[i])
			input = samplersT[i]->input;
		else if (samplersR[i])
			input = samplersR[i]->input;
		else if (samplersS[i])
			input = samplersS[i]->input;

		if ((samplersT[i] && samplersT[i]->input->count != input->count) ||
		    (samplersR[i] && samplersR[i]->input->count != input->count) ||
		    (samplersS[i] && samplersS[i]->input->count != input->count))
		{
			fprintf(stderr, "Warning: skipping animation for node %d due to mismatched sampler counts\n", int(i));
			continue;
		}

		if ((samplersT[i] && samplersT[i]->interpolation != cgltf_interpolation_type_linear) ||
		    (samplersR[i] && samplersR[i]->interpolation != cgltf_interpolation_type_linear) ||
		    (samplersS[i] && samplersS[i]->interpolation != cgltf_interpolation_type_linear))
		{
			fprintf(stderr, "Warning: skipping animation for node %d due to mismatched sampler counts\n", int(i));
			continue;
		}

		if (input->count < 2)
		{
			fprintf(stderr, "Warning: skipping animation for node %d with %d keyframes\n", int(i), int(input->count));
			continue;
		}

		std::vector<float> times(input->count);
		cgltf_accessor_unpack_floats(input, times.data(), times.size());

		Animation animation = {};
		animation.drawIndex = nodeDraws[i];
		animation.lightIndex = nodeLights[i];
		animation.startTime = times[0];
		animation.period = times[1] - times[0];
		animation.keyframeOffset = uint32_t(keyframes.size());
		animation.keyframeCount = uint32_t(input->count);

		std::vector<float> valuesR, valuesT, valuesS;

		if (samplersT[i])
		{
			valuesT.resize(samplersT[i]->output->count * 3);
			cgltf_accessor_unpack_floats(samplersT[i]->output, valuesT.data(), valuesT.size());
		}

		if (samplersR[i])
		{
			valuesR.resize(samplersR[i]->output->count * 4);
			cgltf_accessor_unpack_floats(samplersR[i]->output, valuesR.data(), valuesR.size());
		}

		if (samplersS[i])
		{
			valuesS.resize(samplersS[i]->output->count * 3);
			cgltf_accessor_unpack_floats(samplersS[i]->output, valuesS.data(), valuesS.size());
		}

		cgltf_node nodeCopy = data->nodes[i];

		for (size_t j = 0; j < input->count; ++j)
		{
			if (samplersT[i])
				memcpy(nodeCopy.translation, &valuesT[j * 3], 3 * sizeof(float));

			if (samplersR[i])
				memcpy(nodeCopy.rotation, &valuesR[j * 4], 4 * sizeof(float));

			if (samplersS[i])
				memcpy(nodeCopy.scale, &valuesS[j * 3], 3 * sizeof(float));

			float matrix[16];
			cgltf_node_transform_world(&nodeCopy, matrix);

			float translation[3];
			float rotation[4];
			float scale[3];
			decomposeTransform(translation, rotation, scale, matrix);

			Keyframe kf = {};
			kf.translation = vec3(translation[0], translation[1], translation[2]);
			kf.rotation = quat(rotation[0], rotation[1], rotation[2], rotation[3]);
			kf.scale = std::max(scale[0], std::max(scale[1], scale[2]));

			keyframes.push_back(kf);
		}

		animations.push_back(std::move(animation));
	}

	printf("Loaded %s: %d meshes, %d draws, %d animations, %d vertices in %.2f sec\n",
	    path, int(geometry.meshes.size()), int(draws.size()), int(animations.size()), int(geometry.vertices.size()),
	    double(clock() - timer) / CLOCKS_PER_SEC);

	{
		unsigned int meshletVtxs = 0, meshletTris = 0;

		for (Meshlet& meshlet : geometry.meshlets)
		{
			meshletVtxs += meshlet.vertexCount;
			meshletTris += meshlet.triangleCount;
		}

		printf("Meshlets: %d meshlets, %d triangles, %d vertex refs\n", int(geometry.meshlets.size()), int(meshletTris), int(meshletVtxs));
	}

	return true;
}

void normalizeIndicesForOMM(uint32_t* indices, size_t index_count)
{
	for (size_t i = 0; i < index_count; i += 3)
	{
		unsigned int a = indices[i + 0], b = indices[i + 1], c = indices[i + 2];

		if (b < a && b < c)
		{
			// abc => bca
			unsigned int t = a;
			a = b, b = c, c = t;
		}
		else if (c < a && c < b)
		{
			// abc => cab
			unsigned int t = c;
			c = b, b = a, a = t;
		}

		indices[i + 0] = a;
		indices[i + 1] = b;
		indices[i + 2] = c;
	}
}

void normalizeMeshletsForOMM(Geometry& geometry, const Mesh& mesh)
{
	const MeshLod& lod = mesh.lods[mesh.lodRT];

	for (size_t mi = 0; mi < lod.meshletCount; ++mi)
	{
		const Meshlet& ml = geometry.meshlets[lod.meshletOffset + mi];

		uint32_t* refs = &geometry.meshletdata[ml.dataOffset];
		uint8_t* triangles = reinterpret_cast<uint8_t*>(refs + (ml.shortRefs ? (ml.vertexCount + 1) / 2 : ml.vertexCount));

		for (size_t i = 0; i < size_t(ml.triangleCount) * 3; i += 3)
		{
			uint8_t a = triangles[i + 0], b = triangles[i + 1], c = triangles[i + 2];

			// compare vertex references to match normalizeIndicesForOMM
			uint32_t ra = ml.shortRefs ? (refs[a / 2] >> (a % 2 * 16)) & 0xffff : refs[a];
			uint32_t rb = ml.shortRefs ? (refs[b / 2] >> (b % 2 * 16)) & 0xffff : refs[b];
			uint32_t rc = ml.shortRefs ? (refs[c / 2] >> (c % 2 * 16)) & 0xffff : refs[c];

			if (rb < ra && rb < rc)
			{
				// abc => bca
				triangles[i + 0] = b, triangles[i + 1] = c, triangles[i + 2] = a;
			}
			else if (rc < ra && rc < rb)
			{
				// abc => cab
				triangles[i + 0] = c, triangles[i + 1] = a, triangles[i + 2] = b;
			}
		}
	}
}

void buildSceneOmm(Geometry& geometry, const std::vector<Material>& materials, const std::vector<MeshDraw>& draws, const std::vector<std::string>& texturePaths, int ommStates, int ommMip, bool clrt)
{
	assert(ommStates == 2 || ommStates == 4);

	// resolve per-mesh texture index from draws; -1 = skip, -2 = conflicting draws
	std::vector<int> meshTexture(geometry.meshes.size(), -1);

	for (const MeshDraw& draw : draws)
	{
		// we only need OMMs for transparent meshes
		if (draw.postPass != 1)
			continue;

		int textureIndex = materials[draw.materialIndex].albedoTexture - 1;
		if (textureIndex < 0)
			continue;

		// ensure consistent mesh -> texture mapping
		uint32_t meshIndex = draw.meshIndex;
		if (meshTexture[meshIndex] == -1)
			meshTexture[meshIndex] = textureIndex;
		else if (meshTexture[meshIndex] != textureIndex)
			meshTexture[meshIndex] = -2;
	}

	struct TextureData
	{
		uint32_t width;
		uint32_t height;
		uint32_t levels;
		std::unique_ptr<unsigned char[]> rgba;
	};

	std::vector<uint8_t> requiredTextures(texturePaths.size());
	for (size_t i = 0; i < geometry.meshes.size(); ++i)
		if (meshTexture[i] >= 0)
			requiredTextures[meshTexture[i]] = 1;

	std::vector<TextureData> textures(texturePaths.size());

	for (size_t textureIndex = 0; textureIndex < texturePaths.size(); ++textureIndex)
	{
		if (requiredTextures[textureIndex] == 0)
			continue;

		unsigned int width = 0;
		unsigned int height = 0;
		unsigned int levels = 0;
		unsigned char* rgba = decodeImageRGBA(texturePaths[textureIndex].c_str(), ommMip, width, height, levels);

		if (rgba)
			textures[textureIndex] = { width, height, levels, std::unique_ptr<unsigned char[]>(rgba) };
		else
			printf("Warning: image %s failed to load\n", texturePaths[textureIndex].c_str());
	}

	std::vector<unsigned char> ommData;
	std::vector<unsigned char> ommLevels;
	std::vector<unsigned int> ommOffsets;
	std::vector<int> ommIndices;

	for (size_t i = 0; i < geometry.meshes.size(); ++i)
	{
		Mesh& mesh = geometry.meshes[i];

		if (meshTexture[i] < 0)
			continue;

		TextureData& texture = textures[meshTexture[i]];
		if (!texture.rgba)
			continue;

		std::vector<vec2> texcoords(mesh.vertexCount);
		for (size_t v = 0; v < mesh.vertexCount; ++v)
		{
			const Vertex& vertex = geometry.vertices[mesh.vertexOffset + v];
			texcoords[v].x = meshopt_dequantizeHalf(vertex.tu);
			texcoords[v].y = meshopt_dequantizeHalf(vertex.tv);
		}

		const MeshLod& lod = mesh.lods[mesh.lodRT];

		uint32_t* indexBuffer = geometry.indices.data() + lod.indexOffset;
		uint32_t triangleCount = lod.indexCount / 3;

		// cluster acceleration structures use meshlet triangles, so OMM indices need to follow meshlet triangle order
		std::vector<uint32_t> clusterIndices;

		if (clrt)
		{
			normalizeMeshletsForOMM(geometry, mesh);

			for (size_t mi = 0; mi < lod.meshletCount; ++mi)
			{
				const Meshlet& ml = geometry.meshlets[lod.meshletOffset + mi];

				const uint32_t* refs = &geometry.meshletdata[ml.dataOffset];
				const uint8_t* triangles = reinterpret_cast<const uint8_t*>(refs + (ml.shortRefs ? (ml.vertexCount + 1) / 2 : ml.vertexCount));

				for (size_t k = 0; k < size_t(ml.triangleCount) * 3; ++k)
				{
					uint32_t vi = triangles[k];
					uint32_t ref = ml.shortRefs ? (refs[vi / 2] >> (vi % 2 * 16)) & 0xffff : refs[vi];

					clusterIndices.push_back(ml.baseVertex - mesh.vertexOffset + ref);
				}
			}

			assert(clusterIndices.size() == triangleCount * 3);
			indexBuffer = clusterIndices.data();
		}
		else
		{
			normalizeIndicesForOMM(indexBuffer, triangleCount * 3);
		}

		std::vector<unsigned char> measuredLevels(triangleCount, 0);
		std::vector<unsigned int> measuredSources(triangleCount, 0);
		std::vector<int> measuredIndices(triangleCount, 0);

		size_t ommCount = meshopt_opacityMapMeasure(
		    measuredLevels.data(), measuredSources.data(), measuredIndices.data(),
		    indexBuffer, triangleCount * 3,
		    reinterpret_cast<const float*>(texcoords.data()), mesh.vertexCount, sizeof(vec2),
		    texture.width, texture.height,
		    int(kOmmSubdivisionLevel), kOmmSubdivisionScale / (1 << ommMip));

		uint32_t ommOffset = uint32_t(ommLevels.size());

		ommLevels.resize(ommOffset + ommCount);
		ommOffsets.resize(ommOffset + ommCount);

		size_t dataOffset = ommData.size();
		for (size_t j = 0; j < ommCount; ++j)
		{
			ommLevels[ommOffset + j] = measuredLevels[j];
			ommOffsets[ommOffset + j] = unsigned(dataOffset);
			dataOffset += meshopt_opacityMapEntrySize(measuredLevels[j], ommStates);
		}
		ommData.resize(dataOffset);

		for (size_t j = 0; j < ommCount; ++j)
		{
			uint32_t triangle = measuredSources[j];
			const vec2& uv0 = texcoords[indexBuffer[triangle * 3 + 0]];
			const vec2& uv1 = texcoords[indexBuffer[triangle * 3 + 1]];
			const vec2& uv2 = texcoords[indexBuffer[triangle * 3 + 2]];

			uint8_t* outputData = ommData.data() + ommOffsets[ommOffset + j];

			meshopt_opacityMapRasterize(outputData, ommLevels[ommOffset + j], ommStates, &uv0.x, &uv1.x, &uv2.x,
			    texture.rgba.get() + 3, 4, texture.width * 4, texture.width, texture.height);
		}

		mesh.ommIndexData = ((ommIndices.size() * sizeof(uint32_t)) << 2) | 3; // uint32

		for (size_t j = 0; j < triangleCount; ++j)
			ommIndices.push_back(int(ommOffset + measuredIndices[j]));
	}

	size_t compactCount = meshopt_opacityMapCompact(ommData.data(), ommData.size(), ommLevels.data(), ommOffsets.data(), ommLevels.size(), ommIndices.data(), ommIndices.size(), ommStates);

	size_t compactDataSize = 0;
	if (compactCount > 0)
		compactDataSize = size_t(ommOffsets[compactCount - 1]) + meshopt_opacityMapEntrySize(ommLevels[compactCount - 1], ommStates);

	geometry.ommData.assign(ommData.begin(), ommData.begin() + compactDataSize);
	geometry.ommStates = ommStates;
	geometry.ommDescs.resize(compactCount);
	for (size_t i = 0; i < compactCount; ++i)
		geometry.ommDescs[i] = (ommOffsets[i] << 4) | uint32_t(ommLevels[i]);

	geometry.ommIndices.clear();

	for (Mesh& mesh : geometry.meshes)
	{
		if (mesh.ommIndexData == 0)
			continue;

		const MeshLod& lod = mesh.lods[mesh.lodRT];

		size_t firstTriangle = size_t(mesh.ommIndexData >> 2) / sizeof(uint32_t);
		size_t triangleCount = lod.indexCount / 3;

		int indexBase = -1;
		for (size_t i = firstTriangle; i < firstTriangle + triangleCount; ++i)
			if (ommIndices[i] >= 0 && (indexBase < 0 || indexBase > ommIndices[i]))
				indexBase = ommIndices[i];

		// cluster acceleration structures do not support index base
		if (clrt)
			indexBase = 0;

		int indexRange = 0;
		for (size_t i = firstTriangle; i < firstTriangle + triangleCount; ++i)
			if (ommIndices[i] >= 0 && ommIndices[i] - indexBase >= indexRange)
				indexRange = ommIndices[i] - indexBase + 1;

		// special indices -1..-4 are reserved; usable unsigned range is 0..251 for uint8, 0..65531 for uint16
		uint32_t format = indexRange <= 251 ? 1 : (indexRange <= 65531 ? 2 : 3);
		size_t stride = 1 << (format - 1);

		geometry.ommIndices.resize((geometry.ommIndices.size() + stride - 1) & ~(stride - 1)); // align to stride

		mesh.ommIndexData = (uint32_t(geometry.ommIndices.size()) << 2) | format;
		mesh.ommIndexBase = uint32_t(indexBase < 0 ? 0 : indexBase);

		for (size_t i = firstTriangle; i < firstTriangle + triangleCount; ++i)
		{
			uint32_t index = ommIndices[i] >= 0 ? ommIndices[i] - indexBase : ommIndices[i];

			for (size_t k = 0; k < stride; ++k)
			{
				geometry.ommIndices.push_back(uint8_t(index));
				index >>= 8;
			}
		}
	}

	printf("OMM: %d-state; %d rasterized, %d compacted, %.2f MB array, %.2f MB index\n", ommStates,
	    int(ommOffsets.size()), int(compactCount), double(geometry.ommData.size()) / 1e6, double(geometry.ommIndices.size()) / 1e6);
}
