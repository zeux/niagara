#version 450

layout (constant_id = 0) const bool DILATE = false;

layout(local_size_x = 32, local_size_y = 32, local_size_z = 1) in;

layout(binding = 0, r32f) uniform writeonly image2D outImage;
layout(binding = 1) uniform texture2D inImage;
layout(binding = 2) uniform sampler depthSampler;

layout(push_constant) uniform block
{
	vec2 imageSize;
	int dilate;
};

void main()
{
	uvec2 pos = gl_GlobalInvocationID.xy;

	vec2 uv = (vec2(pos) + vec2(0.5)) / imageSize;
	float depth = 1;

	if (DILATE)
	{
		// Without min reduction, we compute minimum manually and dilate it by one *output* texel so that nearest fetches are conservative
		for (int y = 0; y < dilate; ++y)
			for (int x = 0; x < dilate; ++x)
			{
				ivec2 offset = ivec2(x, y) * 2 - (dilate - 1);
				vec4 depths = textureGatherOffset(sampler2D(inImage, depthSampler), uv, offset);

				depth = min(depth, min(min(depths.x, depths.y), min(depths.z, depths.w)));
			}
	}
	else
	{
		// Sampler is set up to do min reduction, so this computes the minimum depth of a 2x2 texel quad
		depth = texture(sampler2D(inImage, depthSampler), uv).x;
	}

	imageStore(outImage, ivec2(pos), vec4(depth));
}
