// RAW Vulkan reproduction of the x-pass dispatch, bypassing ggml entirely.
// One buffer, explicit descriptor ranges, one pipeline from the fork's SPIR-V.
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.hpp>
#include <cstdio>
#include <fstream>
#include <vector>
#include <array>

static std::vector<char> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(){
    vk::ApplicationInfo app("probe", 1, "probe", 1, VK_API_VERSION_1_2);
    vk::Instance instance = vk::createInstance(vk::InstanceCreateInfo({}, &app));
    auto phys = instance.enumeratePhysicalDevices();
    vk::PhysicalDevice pd = phys[0];
    auto props = pd.getProperties();
    printf("gpu: %s\n", props.deviceName);
    auto qfps = pd.getQueueFamilyProperties();
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < qfps.size(); i++) if (qfps[i].queueFlags & vk::QueueFlagBits::eCompute) { qfi = i; break; }
    float prio = 1.0f;
    vk::DeviceQueueCreateInfo qci({}, qfi, 1, &prio);
    vk::Device device = pd.createDevice(vk::DeviceCreateInfo({}, 1, &qci));
    auto queue = device.getQueue(qfi, 0);

    // buffer 64B: grad@0(8B) c@8(4B) dst@16(8B)
    vk::Buffer buf = device.createBuffer(vk::BufferCreateInfo({}, 64,
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst));
    auto memReq = device.getBufferMemoryRequirements(buf);
    auto mprops = pd.getMemoryProperties();
    uint32_t mti = UINT32_MAX;
    for (uint32_t i = 0; i < mprops.memoryTypes.size(); i++) {
        if (!(memReq.memoryTypeBits & (1u<<i))) continue;
        auto f = mprops.memoryTypes[i].propertyFlags;
        if ((f & vk::MemoryPropertyFlagBits::eHostVisible) && (f & vk::MemoryPropertyFlagBits::eHostCoherent)) { mti = i; break; }
    }
    printf("mti=%u (hostVisible=%d)\n", mti, (int)(bool)(mprops.memoryTypes[mti].propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible));
    vk::DeviceMemory mem = device.allocateMemory({memReq.size, mti}, nullptr);
    device.bindBufferMemory(buf, mem, 0);

    // init host data
    float * h = (float *)device.mapMemory(mem, 0, VK_WHOLE_SIZE);
    for (int i = 0; i < 16; i++) h[i] = 0.0f;
    h[0]=2.0f; h[1]=3.0f;   // grad
    h[2]=11.0f;              // c
    h[4]=0.0f; h[5]=0.0f;    // dst
    device.unmapMemory(mem);
    printf("pre: grad=%.1f,%.1f c=%.1f dst=%.1f,%.1f\n", h[0], h[1], h[2], h[4], h[5]);

    // DSL: 3 storage bindings
    std::array<vk::DescriptorSetLayoutBinding, 3> bs = {{
        {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
    }};
    auto dsl = device.createDescriptorSetLayout({{}, 3, bs.data()});
    vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, 24);
    auto pl = device.createPipelineLayout({{}, 1, &dsl, 1, &pcr});

    vk::DescriptorPoolSize dps(vk::DescriptorType::eStorageBuffer, 3);
    auto pool = device.createDescriptorPool({{}, 1, 1, &dps});
    auto sets = device.allocateDescriptorSets({pool, 1, &dsl});
    vk::DescriptorSet set = sets[0];
    std::array<vk::DescriptorBufferInfo, 3> dbis = {{
        {buf, 0, 8}, {buf, 8, 4}, {buf, 16, 8},
    }};
    device.updateDescriptorSets(vk::WriteDescriptorSet(set, 0, 0, 3, vk::DescriptorType::eStorageBuffer, nullptr, dbis.data()), {});

    // shader
    std::vector<char> spv = read_file("C:/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/ggml/src/ggml-vulkan/vulkan-shaders.spv/ssm_conv_back_x_f32.spv");
    printf("spv size=%zu\n", spv.size());
    auto module = device.createShaderModule(vk::ShaderModuleCreateInfo({}, spv.size(), reinterpret_cast<const uint32_t*>(spv.data())));
    auto pipeline = device.createComputePipeline({}, vk::ComputePipelineCreateInfo({},
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eCompute, module, "main"), pl)).value;

    // push constants {dst_off=0, nc=1, ncs=2, nr=1, n_t=2, n_s=1}
    std::array<uint32_t, 6> pc = {{0, 1, 2, 1, 2, 1}};

    auto cmdpool = device.createCommandPool({vk::CommandPoolCreateFlagBits::eTransient, qfi});
    auto cb = device.allocateCommandBuffers({cmdpool, vk::CommandBufferLevel::ePrimary, 1})[0];
    cb.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
    cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pl, 0, {set}, {});
    cb.pushConstants(pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), pc.data());
    cb.dispatch(1, 2, 1);
    cb.end();
    vk::SubmitInfo si({}, nullptr, {}, 1, &cb, 0, nullptr);
    queue.submit(si, {});
    device.waitIdle();

    h = (float *)device.mapMemory(mem, 0, VK_WHOLE_SIZE);
    printf("after dispatch: dst[0]=%.4f dst[1]=%.4f (expected 22, 33)\n", h[4], h[5]);
    printf("grad still: %.4f %.4f ; c still: %.4f\n", h[0], h[1], h[2]);
    printf("full[0..15]:"); for (int i = 0; i < 16; i++) printf(" %.2f", h[i]); printf("\n");
    device.unmapMemory(mem);

    device.destroyPipeline(pipeline); device.destroyShaderModule(module);
    device.destroyPipelineLayout(pl); device.destroyDescriptorSetLayout(dsl);
    device.destroyDescriptorPool(pool); device.destroyCommandPool(cmdpool);
    device.destroyBuffer(buf); device.freeMemory(mem); device.destroy();
    instance.destroy();
    printf("RAW DONE\n");
    return 0;
}
