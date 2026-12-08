#pragma once

#include "math.h"

#include <stdint.h>

#include <string>
#include <vector>

struct alignas(8) Meshlet
{
	uint16_t center[3];
	uint16_t radius;
	int8_t cone_axis[3];
	int8_t cone_cutoff;

	uint32_t dataOffset; // dataOffset..dataOffset+vertexCount-1 stores vertex indices, we store indices packed in 4b units after that
	uint32_t baseVertex;
	uint8_t vertexCount;
	uint8_t triangleCount;
	uint8_t shortRefs;
	uint8_t padding;
};

struct alignas(16) Material
{
	int albedoTexture;
	int normalTexture;
	int specularTexture;
	int emissiveTexture;

	vec4 diffuseFactor;
	vec4 specularFactor;
	vec3 emissiveFactor;

	uint32_t padding; // TODO: this is fragile
};

struct alignas(16) MeshDraw
{
	vec3 position;
	float scale;
	quat orientation;

	uint32_t meshIndex;
	uint32_t meshletVisibilityOffset;
	uint32_t postPass;
	uint32_t materialIndex;
};

struct alignas(16) Light
{
	vec3 position;
	float range;

	vec3 color;
	float intensity;
};

struct Vertex
{
	uint16_t vx, vy, vz;
	uint16_t tp; // packed tangent: 8-8 octahedral
	uint32_t np; // packed normal: 10-10-10-2 vector + bitangent sign
	uint16_t tu, tv;
};

struct MeshLod
{
	uint32_t indexOffset;
	uint32_t indexCount;
	uint32_t meshletOffset;
	uint32_t meshletCount;
	float error;
};

struct alignas(16) Mesh
{
	vec3 center;
	float radius;

	uint32_t vertexOffset;
	uint32_t vertexCount;

	uint32_t ommIndexData; // 30-bit offset, 2-bit format (1=uint8, 2=uint16, 3=uint32)
	uint32_t ommIndexBase; // base value added to non-negative indices

	uint32_t lodCount;
	uint32_t lodRT;
	uint32_t padding[2]; // TODO: this is fragile

	MeshLod lods[8];
};

struct Geometry
{
	// TODO: remove these vectors - they are just scratch copies that waste space
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	std::vector<Meshlet> meshlets;
	std::vector<uint32_t> meshletdata;
	std::vector<uint16_t> meshletvtx0; // 4 position components per vertex referenced by meshlets in RT LOD, packed tightly
	std::vector<Mesh> meshes;

	uint32_t ommStates = 0;
	std::vector<uint8_t> ommData;
	std::vector<uint8_t> ommIndices;
	std::vector<uint32_t> ommDescs; // 4-bit level + 28-bit offset
};

struct Camera
{
	vec3 position;
	quat orientation;
	float fovY;
	float znear;
};

struct Keyframe
{
	vec3 translation;
	float scale;
	quat rotation;
};

struct Animation
{
	int32_t drawIndex;
	int32_t lightIndex;

	float startTime;
	float period;

	uint32_t keyframeOffset;
	uint32_t keyframeCount;
};

bool loadMesh(Geometry& geometry, const char* path, bool clrt = false);
bool loadScene(Geometry& geometry, std::vector<Material>& materials, std::vector<MeshDraw>& draws, std::vector<Light>& lights, std::vector<std::string>& texturePaths, std::vector<Animation>& animations, std::vector<Keyframe>& keyframes, Camera& camera, vec3& sunDirection, const char* path, bool clrt = false);

void normalizeIndicesForOMM(uint32_t* indices, size_t index_count);
void normalizeMeshletsForOMM(Geometry& geometry, const Mesh& mesh);

void buildSceneOmm(Geometry& geometry, const std::vector<Material>& materials, const std::vector<MeshDraw>& draws, const std::vector<std::string>& texturePaths, int ommStates, int ommMip, bool clrt = false);

bool saveSceneCache(const char* path, const Geometry& geometry, const std::vector<Material>& materials, const std::vector<MeshDraw>& draws, std::vector<Light>& lights, const std::vector<std::string>& texturePaths, const std::vector<Animation>& animations, const std::vector<Keyframe>& keyframes, const Camera& camera, const vec3& sunDirection, uint64_t hashMeta, bool clrtMode, bool compressed, bool verbose);
bool loadSceneCache(const char* path, Geometry& geometry, std::vector<Material>& materials, std::vector<MeshDraw>& draws, std::vector<Light>& lights, std::vector<std::string>& texturePaths, std::vector<Animation>& animations, std::vector<Keyframe>& keyframes, Camera& camera, vec3& sunDirection, uint64_t hashMeta, bool clrtMode, int ommStates);

bool saveSceneCamera(const char* path, const Camera& camera);
bool loadSceneCamera(const char* path, Camera& camera);
