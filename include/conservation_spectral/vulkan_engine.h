#pragma once

#ifdef HAS_VULKAN
#include <vulkan/vulkan.h>
#endif
#include <vector>
#include <string>
#include <optional>
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <algorithm>

namespace conservation_spectral {

class VulkanEngine {
public:
    VulkanEngine();
    ~VulkanEngine();

    VulkanEngine(const VulkanEngine&) = delete;
    VulkanEngine& operator=(const VulkanEngine&) = delete;

    // Pipeline creation
    void createComputePipeline(const std::string& shader_path, const std::string& entry_point = "main");

    // Buffer management
    VkBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, void* allocation = nullptr);
    void uploadData(VkBuffer buffer, const void* data, VkDeviceSize size);
    void downloadData(VkBuffer buffer, void* data, VkDeviceSize size);

    // Dispatch
    void dispatch(uint32_t group_count_x, uint32_t group_count_y = 1, uint32_t group_count_z = 1);
    void waitIdle();

    // Descriptor management
    void bindBuffer(uint32_t binding, VkBuffer buffer);
    void pushConstants(const void* data, VkDeviceSize size);

    VkDevice device() const { return device_; }
    uint32_t computeQueueFamily() const { return compute_queue_family_; }

private:
    void initInstance();
    void initDevice();
    void initDescriptorPool();
    void createDescriptorSet();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    uint32_t compute_queue_family_ = 0;

    VkDescriptorSetLayout descriptor_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    static constexpr uint32_t MAX_BINDINGS = 8;
    VkDescriptorBufferInfo buffer_infos_[MAX_BINDINGS] = {};
    VkWriteDescriptorSet writes_[MAX_BINDINGS] = {};
    bool binding_used_[MAX_BINDINGS] = {};

    VkPhysicalDeviceMemoryProperties memory_properties_;
};

// Utility: compile GLSL to SPIR-V
std::vector<uint32_t> compileGLSL(const std::string& glsl_path);

// High-level spectral operations
struct SpectralResult {
    std::vector<float> laplacian;
    std::vector<float> eigenvectors;   // dominant eigenvector
    std::vector<float> fiedler_vector; // 2nd eigenvector (Fiedler)
    std::vector<float> weights;        // conservation-projected weights
    float dominant_eigenvalue = 0.0f;
};

class ConservationSpectral {
public:
    ConservationSpectral();
    ~ConservationSpectral();

    // Build Laplacian from adjacency matrix on GPU
    std::vector<float> computeLaplacian(const std::vector<float>& adjacency, uint32_t n);

    // Power iteration for dominant eigenvector
    std::vector<float> powerIteration(const std::vector<float>& matrix, uint32_t n,
                                       uint32_t iterations = 100);

    // Fiedler vector (2nd smallest eigenvector of Laplacian)
    std::vector<float> computeFiedler(const std::vector<float>& laplacian, uint32_t n,
                                       uint32_t iterations = 200);

    // Conservation projection
    std::vector<float> conservationProject(const std::vector<float>& eigenvector,
                                            const std::vector<float>& weights, uint32_t n);

    // Full pipeline
    SpectralResult analyze(const std::vector<float>& adjacency, uint32_t n);

private:
    VulkanEngine engine_;
};

} // namespace conservation_spectral
