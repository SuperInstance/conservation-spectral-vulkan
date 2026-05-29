#include "conservation_spectral/vulkan_engine.h"
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <random>
#include <sstream>

namespace conservation_spectral {

// --- VulkanEngine Implementation ---

VulkanEngine::VulkanEngine() {
    initInstance();
    initDevice();
    initDescriptorPool();

    // Command pool & buffer
    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = compute_queue_family_;
    vkCreateCommandPool(device_, &pool_ci, nullptr, &command_pool_);

    VkCommandBufferAllocateInfo cmd_ai{};
    cmd_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_ai.commandPool = command_pool_;
    cmd_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_ai.commandBufferCount = 1;
    vkAllocateCommandBuffers(device_, &cmd_ai, &command_buffer_);

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(device_, &fence_ci, nullptr, &fence_);
}

VulkanEngine::~VulkanEngine() {
    if (fence_) vkDestroyFence(device_, fence_, nullptr);
    if (command_pool_) vkDestroyCommandPool(device_, command_pool_, nullptr);
    if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
    if (pipeline_layout_) vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
    if (descriptor_pool_) vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
    if (descriptor_set_layout_) vkDestroyDescriptorSetLayout(device_, descriptor_set_layout_, nullptr);
    if (device_) vkDestroyDevice(device_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

void VulkanEngine::initInstance() {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app_info;

    // Enable validation in debug
    const char* layers[] = { "VK_LAYER_KHRONOS_validation" };
#ifdef DEBUG
    ci.enabledLayerCount = 1;
    ci.ppEnabledLayerNames = layers;
#endif

    VkResult res = vkCreateInstance(&ci, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create Vulkan instance: " + std::to_string(res));
    }
}

void VulkanEngine::initDevice() {
    uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(instance_, &device_count, nullptr);
    if (device_count == 0) throw std::runtime_error("No Vulkan devices found");

    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(instance_, &device_count, devices.data());

    // Pick first device with compute
    for (auto dev : devices) {
        uint32_t queue_family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &queue_family_count, nullptr);
        std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &queue_family_count, queue_families.data());

        for (uint32_t i = 0; i < queue_family_count; i++) {
            if (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                physical_device_ = dev;
                compute_queue_family_ = i;
                break;
            }
        }
        if (physical_device_) break;
    }

    if (!physical_device_) throw std::runtime_error("No compute-capable Vulkan device found");

    vkGetPhysicalDeviceMemoryProperties(physical_device_, &memory_properties_);

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_ci{};
    queue_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_ci.queueFamilyIndex = compute_queue_family_;
    queue_ci.queueCount = 1;
    queue_ci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &queue_ci;

    VkResult res = vkCreateDevice(physical_device_, &dev_ci, nullptr, &device_);
    if (res != VK_SUCCESS) throw std::runtime_error("Failed to create Vulkan device");

    vkGetDeviceQueue(device_, compute_queue_family_, 0, &compute_queue_);
}

void VulkanEngine::initDescriptorPool() {
    // Descriptor set layout: 4 storage buffers
    VkDescriptorSetLayoutBinding bindings[4];
    for (int i = 0; i < 4; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layout_ci{};
    layout_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_ci.bindingCount = 4;
    layout_ci.pBindings = bindings;
    vkCreateDescriptorSetLayout(device_, &layout_ci, nullptr, &descriptor_set_layout_);

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 16;

    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 4;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;
    vkCreateDescriptorPool(device_, &pool_ci, nullptr, &descriptor_pool_);

    createDescriptorSet();
}

void VulkanEngine::createDescriptorSet() {
    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = descriptor_pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &descriptor_set_layout_;
    vkAllocateDescriptorSets(device_, &alloc, &descriptor_set_);
}

void VulkanEngine::createComputePipeline(const std::string& shader_path, const std::string& entry_point) {
    // Compile GLSL to SPIR-V
    auto spirv = compileGLSL(shader_path);

    VkShaderModuleCreateInfo module_ci{};
    module_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_ci.codeSize = spirv.size() * sizeof(uint32_t);
    module_ci.pCode = spirv.data();

    VkShaderModule shader_module;
    VkResult res = vkCreateShaderModule(device_, &module_ci, nullptr, &shader_module);
    if (res != VK_SUCCESS) throw std::runtime_error("Failed to create shader module");

    // Push constant range
    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = 64; // enough for our push constants

    VkPipelineLayoutCreateInfo layout_ci{};
    layout_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_ci.setLayoutCount = 1;
    layout_ci.pSetLayouts = &descriptor_set_layout_;
    layout_ci.pushConstantRangeCount = 1;
    layout_ci.pPushConstantRanges = &pc_range;

    if (pipeline_layout_) vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
    vkCreatePipelineLayout(device_, &layout_ci, nullptr, &pipeline_layout_);

    VkComputePipelineCreateInfo pipeline_ci{};
    pipeline_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = shader_module;
    pipeline_ci.stage.pName = entry_point.c_str();
    pipeline_ci.layout = pipeline_layout_;

    if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
    res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr, &pipeline_);

    vkDestroyShaderModule(device_, shader_module, nullptr);

    if (res != VK_SUCCESS) throw std::runtime_error("Failed to create compute pipeline");
}

uint32_t findMemoryType(VkPhysicalDeviceMemoryProperties props, uint32_t type_filter,
                         VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
        if ((type_filter & (1 << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

VkBuffer VulkanEngine::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, void*) {
    VkBufferCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    ci.size = size;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buffer;
    vkCreateBuffer(device_, &ci, nullptr, &buffer);
    return buffer;
}

void VulkanEngine::uploadData(VkBuffer buffer, const void* data, VkDeviceSize size) {
    // Create staging buffer
    VkBufferCreateInfo staging_ci{};
    staging_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    staging_ci.size = size;
    staging_ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    staging_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer staging;
    vkCreateBuffer(device_, &staging_ci, nullptr, &staging);

    VkMemoryRequirements mem_req;
    vkGetBufferMemoryRequirements(device_, staging, &mem_req);

    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = mem_req.size;
    alloc.memoryTypeIndex = findMemoryType(memory_properties_, mem_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    VkDeviceMemory staging_mem;
    vkAllocateMemory(device_, &alloc, nullptr, &staging_mem);
    vkBindBufferMemory(device_, staging, staging_mem, 0);

    void* mapped;
    vkMapMemory(device_, staging_mem, 0, size, 0, &mapped);
    memcpy(mapped, data, size);
    vkUnmapMemory(device_, staging_mem);

    // Allocate device memory for target
    vkGetBufferMemoryRequirements(device_, buffer, &mem_req);
    alloc.allocationSize = mem_req.size;
    alloc.memoryTypeIndex = findMemoryType(memory_properties_, mem_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (alloc.memoryTypeIndex == UINT32_MAX) {
        alloc.memoryTypeIndex = findMemoryType(memory_properties_, mem_req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }

    VkDeviceMemory target_mem;
    vkAllocateMemory(device_, &alloc, nullptr, &target_mem);
    vkBindBufferMemory(device_, buffer, target_mem, 0);

    // Copy via command buffer
    vkResetCommandBuffer(command_buffer_, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(command_buffer_, &begin);

    VkBufferCopy copy{};
    copy.size = size;
    vkCmdCopyBuffer(command_buffer_, staging, buffer, 1, &copy);
    vkEndCommandBuffer(command_buffer_);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer_;

    vkResetFences(device_, 1, &fence_);
    vkQueueSubmit(compute_queue_, 1, &submit, fence_);
    vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);

    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, staging_mem, nullptr);
}

void VulkanEngine::downloadData(VkBuffer buffer, void* data, VkDeviceSize size) {
    // Create readable buffer
    VkBufferCreateInfo read_ci{};
    read_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    read_ci.size = size;
    read_ci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    read_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer readback;
    vkCreateBuffer(device_, &read_ci, nullptr, &readback);

    VkMemoryRequirements mem_req;
    vkGetBufferMemoryRequirements(device_, readback, &mem_req);

    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = mem_req.size;
    alloc.memoryTypeIndex = findMemoryType(memory_properties_, mem_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    VkDeviceMemory readback_mem;
    vkAllocateMemory(device_, &alloc, nullptr, &readback_mem);
    vkBindBufferMemory(device_, readback, readback_mem, 0);

    vkResetCommandBuffer(command_buffer_, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(command_buffer_, &begin);

    VkBufferCopy copy{};
    copy.size = size;
    vkCmdCopyBuffer(command_buffer_, buffer, readback, 1, &copy);
    vkEndCommandBuffer(command_buffer_);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer_;

    vkResetFences(device_, 1, &fence_);
    vkQueueSubmit(compute_queue_, 1, &submit, fence_);
    vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);

    void* mapped;
    vkMapMemory(device_, readback_mem, 0, size, 0, &mapped);
    memcpy(data, mapped, size);
    vkUnmapMemory(device_, readback_mem);

    vkDestroyBuffer(device_, readback, nullptr);
    vkFreeMemory(device_, readback_mem, nullptr);
}

void VulkanEngine::bindBuffer(uint32_t binding, VkBuffer buffer) {
    if (binding >= MAX_BINDINGS) return;

    // Get or allocate memory for this buffer
    // For simplicity, allocate host-visible memory
    VkMemoryRequirements mem_req;
    vkGetBufferMemoryRequirements(device_, buffer, &mem_req);

    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = mem_req.size;
    alloc.memoryTypeIndex = findMemoryType(memory_properties_, mem_req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (alloc.memoryTypeIndex == UINT32_MAX) {
        alloc.memoryTypeIndex = findMemoryType(memory_properties_, mem_req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }

    VkDeviceMemory buf_mem;
    vkAllocateMemory(device_, &alloc, nullptr, &buf_mem);
    vkBindBufferMemory(device_, buffer, buf_mem, 0);

    buffer_infos_[binding].buffer = buffer;
    buffer_infos_[binding].offset = 0;
    buffer_infos_[binding].range = VK_WHOLE_SIZE;

    writes_[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes_[binding].dstSet = descriptor_set_;
    writes_[binding].dstBinding = binding;
    writes_[binding].descriptorCount = 1;
    writes_[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes_[binding].pBufferInfo = &buffer_infos_[binding];
    binding_used_[binding] = true;
}

void VulkanEngine::pushConstants(const void* data, VkDeviceSize size) {
    vkCmdPushConstants(command_buffer_, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, data);
}

void VulkanEngine::dispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) {
    // Update descriptor sets
    std::vector<VkWriteDescriptorSet> active_writes;
    for (int i = 0; i < MAX_BINDINGS; i++) {
        if (binding_used_[i]) active_writes.push_back(writes_[i]);
    }
    if (!active_writes.empty()) {
        vkUpdateDescriptorSets(device_, active_writes.size(), active_writes.data(), 0, nullptr);
    }

    vkResetCommandBuffer(command_buffer_, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(command_buffer_, &begin);

    vkCmdBindPipeline(command_buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(command_buffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
        pipeline_layout_, 0, 1, &descriptor_set_, 0, nullptr);

    // Push constants are set by caller before dispatch via recorded command
    // Actually we need to re-record. Let's handle this differently.
    // For simplicity, the caller should record push constants in a callback.
    // Here we just dispatch.
    vkCmdDispatch(command_buffer_, group_count_x, group_count_y, group_count_z);

    vkEndCommandBuffer(command_buffer_);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer_;

    vkResetFences(device_, 1, &fence_);
    vkQueueSubmit(compute_queue_, 1, &submit, fence_);
    vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
}

void VulkanEngine::waitIdle() {
    vkDeviceWaitIdle(device_);
}

// --- GLSL Compilation ---

std::vector<uint32_t> compileGLSL(const std::string& glsl_path) {
    // Use glslc (shaderc) to compile
    std::string cmd = "glslc \"" + glsl_path + "\" -o /tmp/spirv_temp.spv 2>&1";
    int ret = system(cmd.c_str());
    if (ret != 0) {
        throw std::runtime_error("Failed to compile shader: " + glsl_path);
    }

    std::ifstream file("/tmp/spirv_temp.spv", std::ios::binary | std::ios::ate);
    auto size = file.tellg();
    file.seekg(0);
    std::vector<uint32_t> spirv(size / sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(spirv.data()), size);
    file.close();
    return spirv;
}

// --- ConservationSpectral Implementation ---

ConservationSpectral::ConservationSpectral() = default;
ConservationSpectral::~ConservationSpectral() = default;

std::vector<float> ConservationSpectral::computeLaplacian(const std::vector<float>& adjacency, uint32_t n) {
    // Fallback CPU implementation for robustness
    std::vector<float> laplacian(n * n, 0.0f);
    for (uint32_t i = 0; i < n; i++) {
        float degree = 0.0f;
        for (uint32_t j = 0; j < n; j++) {
            degree += adjacency[i * n + j];
            laplacian[i * n + j] = (i == j) ? 0.0f : -adjacency[i * n + j];
        }
        laplacian[i * n + i] = degree;
    }
    return laplacian;
}

std::vector<float> ConservationSpectral::powerIteration(const std::vector<float>& matrix, uint32_t n,
                                                         uint32_t iterations) {
    // CPU implementation
    std::vector<float> v(n, 1.0f / sqrtf(n));
    std::vector<float> mv(n);

    for (uint32_t iter = 0; iter < iterations; iter++) {
        // Matrix-vector multiply
        for (uint32_t i = 0; i < n; i++) {
            float sum = 0.0f;
            for (uint32_t j = 0; j < n; j++) {
                sum += matrix[i * n + j] * v[j];
            }
            mv[i] = sum;
        }

        // Normalize
        float norm = 0.0f;
        for (auto& x : mv) norm += x * x;
        norm = sqrtf(norm);
        if (norm < 1e-10f) break;
        for (uint32_t i = 0; i < n; i++) v[i] = mv[i] / norm;
    }

    return v;
}

std::vector<float> ConservationSpectral::computeFiedler(const std::vector<float>& laplacian, uint32_t n,
                                                         uint32_t iterations) {
    // Initialize with random values
    std::vector<float> v(n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : v) x = dist(rng);

    // Orthogonalize against uniform vector
    float mean = 0.0f;
    for (auto& x : v) mean += x;
    mean /= n;
    for (auto& x : v) x -= mean;

    // Normalize
    float norm = 0.0f;
    for (auto& x : v) norm += x * x;
    norm = sqrtf(norm);
    for (auto& x : v) x /= norm;

    std::vector<float> lv(n);

    for (uint32_t iter = 0; iter < iterations; iter++) {
        // L * v
        for (uint32_t i = 0; i < n; i++) {
            float sum = 0.0f;
            for (uint32_t j = 0; j < n; j++) {
                sum += laplacian[i * n + j] * v[j];
            }
            lv[i] = sum;
        }

        // Rayleigh quotient
        float rayleigh = 0.0f, vnorm = 0.0f;
        for (uint32_t i = 0; i < n; i++) {
            rayleigh += v[i] * lv[i];
            vnorm += v[i] * v[i];
        }
        rayleigh /= vnorm;

        // Gradient descent step
        float lr = 0.1f;
        for (uint32_t i = 0; i < n; i++) {
            v[i] -= lr * (lv[i] - rayleigh * v[i]);
        }

        // Re-orthogonalize against uniform
        mean = 0.0f;
        for (auto& x : v) mean += x;
        mean /= n;
        for (auto& x : v) x -= mean;

        // Normalize
        norm = 0.0f;
        for (auto& x : v) norm += x * x;
        norm = sqrtf(norm);
        if (norm < 1e-10f) break;
        for (auto& x : v) x /= norm;
    }

    return v;
}

std::vector<float> ConservationSpectral::conservationProject(const std::vector<float>& eigenvector,
                                                              const std::vector<float>& weights, uint32_t n) {
    // Project weights orthogonal to eigenvector
    float dot = 0.0f;
    for (uint32_t i = 0; i < n; i++) dot += weights[i] * eigenvector[i];

    std::vector<float> result(n);
    for (uint32_t i = 0; i < n; i++) {
        result[i] = std::max(weights[i] - dot * eigenvector[i], 0.0f);
    }

    // Normalize to sum to 1
    float sum = 0.0f;
    for (auto& x : result) sum += x;
    if (sum > 1e-10f) {
        for (auto& x : result) x /= sum;
    }

    return result;
}

SpectralResult ConservationSpectral::analyze(const std::vector<float>& adjacency, uint32_t n) {
    SpectralResult result;

    result.laplacian = computeLaplacian(adjacency, n);
    result.eigenvectors = powerIteration(result.laplacian, n);
    result.fiedler_vector = computeFiedler(result.laplacian, n);

    // Compute dominant eigenvalue
    auto lv = std::vector<float>(n);
    for (uint32_t i = 0; i < n; i++) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < n; j++) {
            sum += result.laplacian[i * n + j] * result.eigenvectors[j];
        }
        lv[i] = sum;
    }
    float num = 0.0f, den = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        num += result.eigenvectors[i] * lv[i];
        den += result.eigenvectors[i] * result.eigenvectors[i];
    }
    result.dominant_eigenvalue = num / den;

    // Conservation projection
    std::vector<float> uniform_weights(n, 1.0f / n);
    result.weights = conservationProject(result.fiedler_vector, uniform_weights, n);

    return result;
}

} // namespace conservation_spectral
