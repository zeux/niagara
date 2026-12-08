#include "common.h"
#include "scene.h"
#include "config.h"

#include "fileutils.h"

#include "meshoptimizer.h"

#include <stdio.h>
#include <string.h>

const uint32_t kSceneCacheMagic = 0x434E4353; // 'SCNC'
const uint32_t kSceneCacheVersion = 8;
const uint32_t kSceneCameraVersion = 1;

struct SceneHeader
{
	uint32_t magic;
	uint32_t version;

	uint64_t hashMeta;

	uint32_t meshletMaxVertices;
	uint32_t meshletMaxTriangles;

	bool clrtMode;
	bool compressed;

	uint32_t compressedVertexBytes;
	uint32_t compressedIndexBytes;
	uint32_t compressedMeshletDataBytes;
	uint32_t compressedMeshletVtx0Bytes;

	uint32_t vertexCount;
	uint32_t indexCount;
	uint32_t meshletCount;
	uint32_t meshletdataCount;
	uint32_t meshletvtx0Count;
	uint32_t meshCount;

	uint32_t materialCount;
	uint32_t drawCount;
	uint32_t texturePathCount;
	uint32_t lightCount;
	uint32_t animationCount;
	uint32_t keyframeCount;

	uint32_t ommArrayDataSize;
	uint32_t ommIndexDataSize;
	uint32_t ommDescCount;
	uint32_t ommStates;

	Camera camera;
	vec3 sunDirection;
};

struct SceneCameraFile
{
	uint32_t version;
	vec3 position;
	quat orientation;
};

static size_t writeVertexCompressed(const void* vertices, size_t stride, size_t count, FILE* file, int level = 2)
{
	size_t bound = meshopt_encodeVertexBufferBound(count, stride);
	std::vector<unsigned char> buf(bound);
	buf.resize(meshopt_encodeVertexBufferLevel(buf.data(), buf.size(), vertices, count, stride, level));

	fwrite(buf.data(), 1, buf.size(), file);
	return buf.size();
}

static size_t writeIndexCompressed(const uint32_t* indices, size_t count, FILE* file)
{
	size_t bound = meshopt_encodeIndexBufferBound(count, ~0u); // TODO: vertex_count could be optional somehow
	std::vector<unsigned char> buf(bound);
	buf.resize(meshopt_encodeIndexBuffer(buf.data(), buf.size(), indices, count));

	fwrite(buf.data(), 1, buf.size(), file);
	return buf.size();
}

static size_t writeMeshletDataCompressed(const std::vector<Meshlet>& meshlets, const std::vector<uint32_t>& meshletdata, FILE* file)
{
	std::vector<unsigned char> encoded(meshopt_encodeMeshletBound(MESH_MAXVTX, MESH_MAXTRI));
	std::vector<unsigned int> refs(MESH_MAXVTX);

	size_t total = 0;

	for (const Meshlet& meshlet : meshlets)
	{
		const uint32_t* data = meshletdata.data() + meshlet.dataOffset;
		size_t vertexWords = meshlet.shortRefs ? (meshlet.vertexCount + 1) / 2 : meshlet.vertexCount;

		const unsigned int* vertices = data;
		if (meshlet.shortRefs)
		{
			const uint16_t* refs16 = reinterpret_cast<const uint16_t*>(data);
			for (unsigned int i = 0; i < meshlet.vertexCount; ++i)
				refs[i] = refs16[i];

			vertices = refs.data();
		}

		const unsigned char* triangles = reinterpret_cast<const unsigned char*>(data + vertexWords);
		size_t encodedSize = meshopt_encodeMeshlet(encoded.data(), encoded.size(), vertices, meshlet.vertexCount, triangles, meshlet.triangleCount);
		uint16_t encodedSize16 = uint16_t(encodedSize);

		fwrite(&encodedSize16, sizeof(encodedSize16), 1, file);
		fwrite(encoded.data(), 1, encodedSize, file);

		total += sizeof(encodedSize16) + encodedSize;
	}

	return total;
}

bool saveSceneCache(const char* path, const Geometry& geometry, const std::vector<Material>& materials, const std::vector<MeshDraw>& draws, std::vector<Light>& lights, const std::vector<std::string>& texturePaths, const std::vector<Animation>& animations, const std::vector<Keyframe>& keyframes, const Camera& camera, const vec3& sunDirection, uint64_t hashMeta, bool clrtMode, bool compressed, bool verbose)
{
	FILE* file = fopen(path, "wb");
	if (!file)
		return false;

	SceneHeader header;
	memset(&header, 0, sizeof(header));

	header.magic = kSceneCacheMagic;
	header.version = kSceneCacheVersion;

	header.hashMeta = hashMeta;

	header.meshletMaxVertices = MESH_MAXVTX;
	header.meshletMaxTriangles = MESH_MAXTRI;
	header.clrtMode = clrtMode;
	header.compressed = compressed;

	header.vertexCount = geometry.vertices.size();
	header.indexCount = geometry.indices.size();
	header.meshletCount = geometry.meshlets.size();
	header.meshletdataCount = geometry.meshletdata.size();
	header.meshletvtx0Count = geometry.meshletvtx0.size();
	header.meshCount = geometry.meshes.size();
	header.materialCount = materials.size();
	header.drawCount = draws.size();
	header.texturePathCount = texturePaths.size();
	header.lightCount = lights.size();
	header.animationCount = animations.size();
	header.keyframeCount = keyframes.size();
	header.ommArrayDataSize = geometry.ommData.size();
	header.ommIndexDataSize = geometry.ommIndices.size();
	header.ommDescCount = geometry.ommDescs.size();
	header.ommStates = geometry.ommStates;

	header.camera = camera;
	header.sunDirection = sunDirection;

	fwrite(&header, sizeof(header), 1, file);

	if (compressed)
		header.compressedVertexBytes = writeVertexCompressed(geometry.vertices.data(), sizeof(Vertex), geometry.vertices.size(), file);
	else
		fwrite(geometry.vertices.data(), sizeof(Vertex), geometry.vertices.size(), file);

	if (compressed)
		header.compressedIndexBytes = writeIndexCompressed(geometry.indices.data(), geometry.indices.size(), file);
	else
		fwrite(geometry.indices.data(), sizeof(uint32_t), geometry.indices.size(), file);

	fwrite(geometry.meshlets.data(), sizeof(Meshlet), geometry.meshlets.size(), file);
	if (compressed)
		header.compressedMeshletDataBytes = writeMeshletDataCompressed(geometry.meshlets, geometry.meshletdata, file);
	else
		fwrite(geometry.meshletdata.data(), sizeof(uint32_t), geometry.meshletdata.size(), file);

	if (compressed)
		header.compressedMeshletVtx0Bytes = writeVertexCompressed(geometry.meshletvtx0.data(), sizeof(uint16_t) * 4, geometry.meshletvtx0.size() / 4, file);
	else
		fwrite(geometry.meshletvtx0.data(), sizeof(uint16_t), geometry.meshletvtx0.size(), file);

	fwrite(geometry.meshes.data(), sizeof(Mesh), geometry.meshes.size(), file);
	fwrite(materials.data(), sizeof(Material), materials.size(), file);
	fwrite(draws.data(), sizeof(MeshDraw), draws.size(), file);
	fwrite(lights.data(), sizeof(Light), lights.size(), file);
	fwrite(animations.data(), sizeof(Animation), animations.size(), file);
	fwrite(keyframes.data(), sizeof(Keyframe), keyframes.size(), file);

	fwrite(geometry.ommData.data(), 1, geometry.ommData.size(), file);
	fwrite(geometry.ommIndices.data(), 1, geometry.ommIndices.size(), file);
	fwrite(geometry.ommDescs.data(), sizeof(uint32_t), geometry.ommDescs.size(), file);

	for (const std::string& path : texturePaths)
	{
		char buf[256] = {};
		strncpy(buf, path.c_str(), sizeof(buf) - 1);
		fwrite(buf, sizeof(buf), 1, file);
	}

	// fixup final header
	fseek(file, 0, SEEK_SET);
	fwrite(&header, sizeof(header), 1, file);

	fclose(file);

	if (verbose)
	{
		printf("Scene cache saved to %s\n", path);

		if (compressed)
			printf("Vertex data: %.2f MB (%.2f MB compressed)\n", double(geometry.vertices.size() * sizeof(Vertex)) / 1e6, double(header.compressedVertexBytes) / 1e6);
		else
			printf("Vertex data: %.2f MB\n", double(geometry.vertices.size() * sizeof(Vertex)) / 1e6);

		if (compressed)
			printf("Index data: %.2f MB (%.2f MB compressed)\n", double(geometry.indices.size() * sizeof(uint32_t)) / 1e6, double(header.compressedIndexBytes) / 1e6);
		else
			printf("Index data: %.2f MB\n", double(geometry.indices.size() * sizeof(uint32_t)) / 1e6);

		printf("Meshlet headers: %.2f MB\n", double(geometry.meshlets.size() * sizeof(Meshlet)) / 1e6);

		if (compressed)
			printf("Meshlet data: %.2f MB (%.2f MB compressed)\n", double(geometry.meshletdata.size() * sizeof(uint32_t)) / 1e6, double(header.compressedMeshletDataBytes) / 1e6);
		else
			printf("Meshlet data: %.2f MB\n", double(geometry.meshletdata.size() * sizeof(uint32_t)) / 1e6);

		if (compressed)
			printf("Meshlet RT data: %.2f MB (%.2f MB compressed)\n", double(geometry.meshletvtx0.size() * sizeof(uint16_t)) / 1e6, double(header.compressedMeshletVtx0Bytes) / 1e6);
		else
			printf("Meshlet RT data: %.2f MB\n", double(geometry.meshletvtx0.size() * sizeof(uint16_t)) / 1e6);

		printf("OMM array data: %.2f MB\n", double(geometry.ommData.size()) / 1e6);
		printf("OMM index data: %.2f MB\n", double(geometry.ommIndices.size()) / 1e6);
	}

	return true;
}

static void read(void* data, size_t size, size_t count, void* fileMemory, size_t& fileOffset)
{
	memcpy(data, (char*)fileMemory + fileOffset, size * count);
	fileOffset += size * count;
}

static void readVertexCompressed(void* data, size_t size, size_t count, size_t compressedBytes, void* fileMemory, size_t& fileOffset)
{
	meshopt_decodeVertexBuffer(data, count, size, (unsigned char*)fileMemory + fileOffset, compressedBytes);
	fileOffset += compressedBytes;
}

static void readIndexCompressed(unsigned int* data, size_t count, size_t compressedBytes, void* fileMemory, size_t& fileOffset)
{
	meshopt_decodeIndexBuffer(data, count, (unsigned char*)fileMemory + fileOffset, compressedBytes);
	fileOffset += compressedBytes;
}

static void readMeshletDataCompressed(const std::vector<Meshlet>& meshlets, std::vector<uint32_t>& meshletdata, void* fileMemory, size_t& fileOffset)
{
	for (const Meshlet& meshlet : meshlets)
	{
		uint16_t encodedSize = 0;
		read(&encodedSize, sizeof(encodedSize), 1, fileMemory, fileOffset);

		uint32_t* data = meshletdata.data() + meshlet.dataOffset;

		size_t vertexWords = meshlet.shortRefs ? (meshlet.vertexCount + 1) / 2 : meshlet.vertexCount;
		size_t vertexSize = meshlet.shortRefs ? 2 : 4;

		meshopt_decodeMeshlet(data, meshlet.vertexCount, vertexSize, data + vertexWords, meshlet.triangleCount, 3, (unsigned char*)fileMemory + fileOffset, encodedSize);
		fileOffset += encodedSize;
	}
}

bool loadSceneCache(const char* path, Geometry& geometry, std::vector<Material>& materials, std::vector<MeshDraw>& draws, std::vector<Light>& lights, std::vector<std::string>& texturePaths, std::vector<Animation>& animations, std::vector<Keyframe>& keyframes, Camera& camera, vec3& sunDirection, uint64_t hashMeta, bool clrtMode, int ommStates)
{
	size_t fileSize;
	void* file = mmapFile(path, &fileSize);
	if (!file || fileSize < sizeof(SceneHeader))
		return false;

	SceneHeader header = {};
	memcpy(&header, file, sizeof(header));

	if (header.magic != kSceneCacheMagic || header.version != kSceneCacheVersion ||
	    header.hashMeta != hashMeta ||
	    header.meshletMaxVertices != MESH_MAXVTX || header.meshletMaxTriangles != MESH_MAXTRI ||
	    header.clrtMode != clrtMode || header.ommStates != uint32_t(ommStates))
	{
		unmapFile(file, fileSize);
		return false;
	}

	size_t fileOffset = sizeof(header);

	geometry.vertices.resize(header.vertexCount);
	geometry.indices.resize(header.indexCount);
	geometry.meshlets.resize(header.meshletCount);
	geometry.meshletdata.resize(header.meshletdataCount);
	geometry.meshletvtx0.resize(header.meshletvtx0Count);
	geometry.meshes.resize(header.meshCount);
	geometry.ommStates = header.ommStates;
	geometry.ommData.resize(header.ommArrayDataSize);
	geometry.ommIndices.resize(header.ommIndexDataSize);
	geometry.ommDescs.resize(header.ommDescCount);

	materials.resize(header.materialCount);
	draws.resize(header.drawCount);
	texturePaths.resize(header.texturePathCount);
	lights.resize(header.lightCount);
	animations.resize(header.animationCount);
	keyframes.resize(header.keyframeCount);

	if (header.compressed)
		readVertexCompressed(geometry.vertices.data(), sizeof(Vertex), geometry.vertices.size(), header.compressedVertexBytes, file, fileOffset);
	else
		read(geometry.vertices.data(), sizeof(Vertex), geometry.vertices.size(), file, fileOffset);

	if (header.compressed)
		readIndexCompressed(geometry.indices.data(), geometry.indices.size(), header.compressedIndexBytes, file, fileOffset);
	else
		read(geometry.indices.data(), sizeof(uint32_t), geometry.indices.size(), file, fileOffset);

	read(geometry.meshlets.data(), sizeof(Meshlet), geometry.meshlets.size(), file, fileOffset);
	if (header.compressed)
		readMeshletDataCompressed(geometry.meshlets, geometry.meshletdata, file, fileOffset);
	else
		read(geometry.meshletdata.data(), sizeof(uint32_t), geometry.meshletdata.size(), file, fileOffset);

	if (header.compressed)
		readVertexCompressed(geometry.meshletvtx0.data(), sizeof(uint16_t) * 4, geometry.meshletvtx0.size() / 4, header.compressedMeshletVtx0Bytes, file, fileOffset);
	else
		read(geometry.meshletvtx0.data(), sizeof(uint16_t), geometry.meshletvtx0.size(), file, fileOffset);

	read(geometry.meshes.data(), sizeof(Mesh), geometry.meshes.size(), file, fileOffset);
	read(materials.data(), sizeof(Material), materials.size(), file, fileOffset);
	read(draws.data(), sizeof(MeshDraw), draws.size(), file, fileOffset);
	read(lights.data(), sizeof(Light), lights.size(), file, fileOffset);
	read(animations.data(), sizeof(Animation), animations.size(), file, fileOffset);
	read(keyframes.data(), sizeof(Keyframe), keyframes.size(), file, fileOffset);

	read(geometry.ommData.data(), 1, geometry.ommData.size(), file, fileOffset);
	read(geometry.ommIndices.data(), 1, geometry.ommIndices.size(), file, fileOffset);
	read(geometry.ommDescs.data(), sizeof(uint32_t), geometry.ommDescs.size(), file, fileOffset);

	for (Mesh& mesh : geometry.meshes)
		if (mesh.ommIndexData)
		{
			const MeshLod& lod = mesh.lods[mesh.lodRT];

			uint32_t* indexBuffer = geometry.indices.data() + lod.indexOffset;
			uint32_t triangleCount = lod.indexCount / 3;

			normalizeIndicesForOMM(indexBuffer, triangleCount * 3);

			if (clrtMode)
				normalizeMeshletsForOMM(geometry, mesh);
		}

	for (std::string& path : texturePaths)
	{
		char buf[256] = {};
		read(buf, sizeof(buf), 1, file, fileOffset);
		buf[sizeof(buf) - 1] = 0;

		path = buf;
	}

	unmapFile(file, fileSize);

	camera = header.camera;
	sunDirection = header.sunDirection;

	return true;
}

bool saveSceneCamera(const char* path, const Camera& camera)
{
	FILE* file = fopen(path, "wb");
	if (!file)
		return false;

	SceneCameraFile data = {};
	data.version = kSceneCameraVersion;
	data.position = camera.position;
	data.orientation = camera.orientation;

	bool ok = fwrite(&data, sizeof(data), 1, file) == 1;
	fclose(file);

	return ok;
}

bool loadSceneCamera(const char* path, Camera& camera)
{
	size_t fileSize = 0;
	void* file = mmapFile(path, &fileSize);
	if (!file)
		return false;

	if (fileSize != sizeof(SceneCameraFile))
	{
		unmapFile(file, fileSize);
		return false;
	}

	SceneCameraFile data = {};
	memcpy(&data, file, sizeof(data));
	unmapFile(file, fileSize);

	if (data.version != kSceneCameraVersion)
		return false;

	camera.position = data.position;
	camera.orientation = data.orientation;

	return true;
}
