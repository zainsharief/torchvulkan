#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#define VOLK_IMPLEMENTATION
#include "vulkan_context.h"
#include "generator.h"
#include "shader.h"
#include "autotuner.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __APPLE__
#include <dlfcn.h>
#include <filesystem>
#endif

#ifndef _WIN32
#include <pthread.h>
#endif

// VK_KHR_shader_bfloat16 is newer than some Vulkan SDKs still in use (1.4.309 lacks
// it). These are its definitions from vulkan_core.h, so whether bfloat16 runs on
// the GPU depends on the device, not on which headers the build happened to find.
#ifndef VK_KHR_shader_bfloat16
#define VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME "VK_KHR_shader_bfloat16"
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR = static_cast<VkStructureType>(1000141000);
typedef struct VkPhysicalDeviceShaderBfloat16FeaturesKHR {
    VkStructureType    sType;
    void*              pNext;
    VkBool32           shaderBFloat16Type;
    VkBool32           shaderBFloat16DotProduct;
    VkBool32           shaderBFloat16CooperativeMatrix;
} VkPhysicalDeviceShaderBfloat16FeaturesKHR;
#endif

// the same for VK_VALVE_shader_mixed_float_dot_product (1.4.3xx; the Windows CI's 1.3.296 lacks it)
#ifndef VK_VALVE_shader_mixed_float_dot_product
#define VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME "VK_VALVE_shader_mixed_float_dot_product"
static constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE = static_cast<VkStructureType>(1000673000);
typedef struct VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE {
    VkStructureType    sType;
    void*              pNext;
    VkBool32           shaderMixedFloatDotProductFloat16AccFloat32;
    VkBool32           shaderMixedFloatDotProductFloat16AccFloat16;
    VkBool32           shaderMixedFloatDotProductBFloat16Acc;
    VkBool32           shaderMixedFloatDotProductFloat8AccFloat32;
} VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE;
#endif

thread_local c10::DeviceIndex VulkanContext::currentDeviceIndex;

static bool isEnvSet(const char* name)
{
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

// a byte count from the environment: the user writes bytes, and a value we cannot read is worth
// reporting rather than ignoring
static uint64_t env_bytes(const char* name)
{
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return 0;
    char* end = nullptr;
    errno = 0;
    unsigned long long parsed = std::strtoull(value, &end, 10);
    if (value[0] == '-' || end == value || end == nullptr || *end != '\0' || errno == ERANGE)
    {
        TORCH_WARN("torchvulkan [WARNING]: ", name, "='", value, "' is not a byte count; ignoring it.");
        return 0;
    }
    return static_cast<uint64_t>(parsed);
}

static bool llpcSetTooLate = false;

static VkResult loadVulkan()
{
#ifdef __APPLE__
    setenv("MVK_CONFIG_LOG_LEVEL", "2", 0);

    Dl_info info{};
    if (!isEnvSet("TORCHVULKAN_SYSTEM_VULKAN") && dladdr(reinterpret_cast<const void*>(&loadVulkan), &info) && info.dli_fname != nullptr) 
    {
        auto bundled = std::filesystem::path(info.dli_fname).parent_path() / "libMoltenVK.dylib";
        if (std::filesystem::exists(bundled)) {
            void* module = dlopen(bundled.c_str(), RTLD_NOW | RTLD_LOCAL);
            auto getInstanceProcAddr = module ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(module, "vkGetInstanceProcAddr")) : nullptr;
            if (getInstanceProcAddr != nullptr) {
                volkInitializeCustom(getInstanceProcAddr);
                return VK_SUCCESS;
            }
            const char* error = dlerror();
            TORCH_WARN("torchvulkan: failed to load the bundled MoltenVK (", error ? error : "vkGetInstanceProcAddr not found", "); falling back to the system Vulkan loader.");
        }
    }
#endif
#ifdef _WIN32
    // AMD's Windows driver compiles with LLPC instead of its default compiler when AMD_ENABLE_LLPC=1 is set as it loads;
    // the default compiler miscompiles some of our shaders on RDNA1/2
    const char* llpc = std::getenv("TORCHVULKAN_AMD_LLPC");
    bool llpcOff = llpc != nullptr && llpc[0] == '0';
    if (!llpcOff && std::getenv("AMD_ENABLE_LLPC") == nullptr) {
        if (_putenv_s("AMD_ENABLE_LLPC", "1") != 0) {
            TORCH_WARN("torchvulkan [WARNING]: could not set AMD_ENABLE_LLPC=1, so AMD's driver keeps its default shader compiler, which miscompiles some kernels on RDNA1/2 (#78).");
        } else {
            // the driver is also an implicit layer, so any Vulkan instance created earlier in the process has loaded it
            llpcSetTooLate = GetModuleHandleW(L"amdvlk64.dll") != nullptr;
        }
    }
#endif
    return volkInitialize();
}

inline constexpr VkComponentTypeKHR COMPONENT_TYPE_BFLOAT16 = static_cast<VkComponentTypeKHR>(1000141000);

static c10::ScalarType coop_component_to_scalar(VkComponentTypeKHR type)
{
    switch (type) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return at::ScalarType::Half;
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return at::ScalarType::Float;
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return at::ScalarType::Double;
        case COMPONENT_TYPE_BFLOAT16:       return at::ScalarType::BFloat16;
        case VK_COMPONENT_TYPE_SINT8_KHR:   return at::ScalarType::Char;
        case VK_COMPONENT_TYPE_SINT16_KHR:  return at::ScalarType::Short;
        case VK_COMPONENT_TYPE_SINT32_KHR:  return at::ScalarType::Int;
        case VK_COMPONENT_TYPE_SINT64_KHR:  return at::ScalarType::Long;
        case VK_COMPONENT_TYPE_UINT8_KHR:   return at::ScalarType::Byte;
        case VK_COMPONENT_TYPE_UINT16_KHR:  return at::ScalarType::UInt16;
        case VK_COMPONENT_TYPE_UINT32_KHR:  return at::ScalarType::UInt32;
        case VK_COMPONENT_TYPE_UINT64_KHR:  return at::ScalarType::UInt64;
        default:                            return at::ScalarType::Undefined;
    }
}

// A dtype the device can't run natively runs as its emulated type. TORCHVULKAN_EMULATE=1 emulates every dtype that
// has one, to test those paths on devices that run them all natively. float64 has none: without shaderFloat64 no
// variant matches, so it falls back to the CPU.
static void chooseModes(DeviceContext& device)
{
    using Mode = torchvulkan::DtypeMode;
    bool force = isEnvSet("TORCHVULKAN_EMULATE");
    auto set = [&](c10::ScalarType dtype, bool native) { device.dtype_mode[static_cast<size_t>(dtype)] = native && !force ? Mode::NATIVE : Mode::EMULATED; };

    device.dtype_mode.fill(Mode::NATIVE);
    device.dtype_mode[static_cast<size_t>(c10::ScalarType::Double)] = device.support_float64 ? Mode::NATIVE : Mode::EMULATED;
    set(c10::ScalarType::Half, device.support_float16);
    set(c10::ScalarType::BFloat16, device.support_bfloat16);
    for (c10::ScalarType f8 : {c10::ScalarType::Float8_e4m3fn, c10::ScalarType::Float8_e5m2, c10::ScalarType::Float8_e4m3fnuz,
                               c10::ScalarType::Float8_e5m2fnuz, c10::ScalarType::Float8_e8m0fnu}) {
        set(f8, false);
    }
    set(c10::ScalarType::Short, device.support_int16);
    set(c10::ScalarType::UInt16, device.support_int16);
    set(c10::ScalarType::Char, device.support_int8);
    set(c10::ScalarType::Byte, device.support_int8);
    set(c10::ScalarType::Bool, device.support_int8);
}

static std::atomic<bool> contextInitialized{false};
static std::atomic<bool> inBadFork{false};
static std::atomic<bool> contextShutDown{false};
static std::atomic<VulkanContext*> contextInstance{nullptr};
static std::atomic<uint64_t> validationErrors{0};

static VKAPI_ATTR VkBool32 VKAPI_CALL validationCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /* types */,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* /* user_data */)
{
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        validationErrors++;
        std::fprintf(stderr, "torchvulkan [VALIDATION]: %s\n", data->pMessage);
    }
    return VK_FALSE;
}

// device types in the order devices are numbered: a discrete GPU becomes device 0, a software rasterizer last
static int deviceTypeRank(VkPhysicalDeviceType type)
{
    switch (type)
    {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 0;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return 4;
        default: return 3;
    }
}

#ifndef _WIN32
// a forked child shares the parent's driver state, which is not valid in the child
static void markForkedChild() { inBadFork = contextInitialized.load(); }

// destroys the devices and the instance at process exit
void VulkanContext::ShutdownAtExit()
{
    if (inBadFork) return;
    VulkanContext* context = contextInstance.exchange(nullptr);
    if (context == nullptr) return;
    contextShutDown = true;
    context->destroy();
}
#endif

VulkanContext& VulkanContext::Instance()
{
    TORCH_CHECK(!inBadFork,
        "torchvulkan [ERROR]: Cannot use Vulkan in a forked subprocess after the parent process initialised it. "
        "Use the 'spawn' start method (e.g. multiprocessing_context='spawn' for a DataLoader)."
    );
    TORCH_CHECK(!contextShutDown, "torchvulkan [ERROR]: Vulkan was used after the process began shutting down.");

    static VulkanContext* vulkanContextInstance = []() {
#ifndef _WIN32
        pthread_atfork(nullptr, nullptr, markForkedChild);
#endif
        VulkanContext* context = new VulkanContext();
        contextInstance = context;
        contextInitialized = true;
#ifndef _WIN32
        // not on Windows: there atexit in a DLL runs during DLL unload, where calling into the
        // driver is unsafe, and the driver does not crash at exit
        std::atexit(ShutdownAtExit);
#endif
        return context;
    }();
    return *vulkanContextInstance;
}

VulkanContext::VulkanContext()
{
    initVulkan();
    createDeviceContexts();
    createDeviceWithExtensions();
    createDeviceAllocator();
    createDeviceCommandPools();
    validateDevices();
    createGenerators();
}

void VulkanContext::initVulkan()
{
    VkResult result = loadVulkan();
    TORCH_CHECK(result == VK_SUCCESS, "torchvulkan [ERROR]: Failed to initialize volk with error code ", result, ". Vulkan loader cannot be found.");

    uint32_t instanceVersion = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion != nullptr) vkEnumerateInstanceVersion(&instanceVersion);
    TORCH_CHECK(instanceVersion >= apiVersion, "torchvulkan [ERROR]: Vulkan 1.3 or newer is required, but the Vulkan loader only supports ",
        VK_API_VERSION_MAJOR(instanceVersion), ".", VK_API_VERSION_MINOR(instanceVersion), "."
    );

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "torchvulkan";
    appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
    appInfo.pEngineName = "torchvulkan backend";
    appInfo.engineVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
    appInfo.apiVersion = apiVersion;

    uint32_t extensionCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> supportedExtensions(extensionCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &extensionCount, supportedExtensions.data());

    auto hasExt = [&](const char* extName) {
        for (const auto& ext : supportedExtensions) if (strcmp(ext.extensionName, extName) == 0) return true;
        return false;
    };

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;
    std::vector<const char*> instanceExtensions;
    std::vector<const char*> instanceLayers;

    #ifdef __APPLE__
    if (hasExt("VK_KHR_portability_enumeration")) {
        instanceExtensions.push_back("VK_KHR_portability_enumeration");
        createInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    #endif

    // the validation layer is on with TORCHVULKAN_VALIDATION=1 (=sync adds synchronization validation)
    const char* validationSetting = std::getenv("TORCHVULKAN_VALIDATION");
    bool wantValidation = isEnvSet("TORCHVULKAN_VALIDATION");
    bool wantSyncValidation = validationSetting != nullptr && std::strcmp(validationSetting, "sync") == 0;
    bool hasValidation = false;

    if (wantValidation) {
        uint32_t layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> supportedLayers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, supportedLayers.data());
        for (const auto& layer : supportedLayers) {
            if (strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0) hasValidation = true;
        }
        if (hasValidation) instanceLayers.push_back("VK_LAYER_KHRONOS_validation");
        else TORCH_WARN("torchvulkan [WARNING]: Validation was requested, but VK_LAYER_KHRONOS_validation is not installed.");
    }

    bool hasDebugUtils = hasValidation && hasExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (hasDebugUtils) instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    VkValidationFeatureEnableEXT syncValidation = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    VkValidationFeaturesEXT validationFeatures{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    validationFeatures.enabledValidationFeatureCount = 1;
    validationFeatures.pEnabledValidationFeatures = &syncValidation;
    if (hasValidation && wantSyncValidation) {
        // VK_EXT_validation_features is provided by the layer itself
        instanceExtensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        createInfo.pNext = &validationFeatures;
    }

    createInfo.enabledExtensionCount = static_cast<uint32_t>(instanceExtensions.size());
    createInfo.ppEnabledExtensionNames = instanceExtensions.data();

    createInfo.enabledLayerCount = static_cast<uint32_t>(instanceLayers.size());
    createInfo.ppEnabledLayerNames = instanceLayers.data();

    result = vkCreateInstance(&createInfo, nullptr, &instance);
    TORCH_CHECK(result == VK_SUCCESS, "torchvulkan [ERROR]: Failed to initialize Vulkan with error code ", result, ".");

    volkLoadInstance(instance);

    if (hasDebugUtils) {
        VkDebugUtilsMessengerCreateInfoEXT messengerInfo{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        messengerInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        messengerInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        messengerInfo.pfnUserCallback = validationCallback;
        if (vkCreateDebugUtilsMessengerEXT(instance, &messengerInfo, nullptr, &debugMessenger) != VK_SUCCESS) debugMessenger = VK_NULL_HANDLE;
    }

    isStrict_ = isEnvSet("TORCHVULKAN_STRICT");
    enableProfiling_ = isEnvSet("TORCHVULKAN_PROFILE");
}

void VulkanContext::createDeviceContexts()
{
    uint32_t physicalDeviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &physicalDeviceCount, nullptr);

    std::vector<VkPhysicalDevice> physicalDevices(physicalDeviceCount);
    vkEnumeratePhysicalDevices(instance, &physicalDeviceCount, physicalDevices.data());

    std::stable_sort(physicalDevices.begin(), physicalDevices.end(), [](VkPhysicalDevice a, VkPhysicalDevice b) {
        VkPhysicalDeviceProperties pa, pb;
        vkGetPhysicalDeviceProperties(a, &pa);
        vkGetPhysicalDeviceProperties(b, &pb);
        return deviceTypeRank(pa.deviceType) < deviceTypeRank(pb.deviceType);
    });

    for (const VkPhysicalDevice& physicalDevice : physicalDevices) 
    {                
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(physicalDevice, &props);
        if (props.apiVersion < apiVersion) {
            TORCH_WARN("torchvulkan [WARNING]: Vulkan device '", props.deviceName, "' only supports Vulkan ", VK_API_VERSION_MAJOR(props.apiVersion), ".",
                VK_API_VERSION_MINOR(props.apiVersion), " (1.3 or newer is required) and will be skipped.");
            continue;
        }

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
        if (queueFamilyCount == 0) {
            TORCH_WARN("torchvulkan [WARNING]: Vulkan device '", props.deviceName, "' does not have any queue families and will be skipped.");
            continue;
        }
    
        std::vector<VkQueueFamilyProperties> families(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, families.data());
        
        // if there is a dedicated compute core, we pick that, otherwise we pick any compute & graphics core
        int32_t bestQueueFamily = -1;
        for (uint32_t i = 0; i < queueFamilyCount; i++) 
        {
            if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            bestQueueFamily = i;
            if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;   
        }
        // make sure there exists a compute core
        if (bestQueueFamily == -1) {
            TORCH_WARN("torchvulkan [WARNING]: Vulkan device '", props.deviceName, "' does not have a compute queue family and will be skipped.");
            continue;
        }

        DeviceContext* context = new DeviceContext();
        context->physicalDevice = physicalDevice;
        context->computeQueueFamily = bestQueueFamily;

        VkPhysicalDeviceVulkan13Properties props13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceVulkan12Properties props12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        props12.pNext = &props13;
        VkPhysicalDeviceIDProperties idProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        idProps.pNext = &props12;
        VkPhysicalDeviceDrmPropertiesEXT drmProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
        uint32_t extCount = 0;
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, exts.data());
        for (const VkExtensionProperties& ext : exts) {
            if (strcmp(ext.extensionName, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME) == 0) {
                drmProps.pNext = idProps.pNext;
                idProps.pNext = &drmProps;
            }
        }
        VkPhysicalDeviceSubgroupProperties subgroupProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        subgroupProps.pNext = &idProps;

        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &subgroupProps;

        vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
        // an integrated GPU's memory is system memory already
        if (props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            if (idProps.deviceLUIDValid) context->os_memory.openAdapter(idProps.deviceLUID);
            if (drmProps.hasRender) context->os_memory.openRenderNode(drmProps.renderMajor, drmProps.renderMinor);
        }

        VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features2.pNext = &features13;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &features2);

        context->properties = props2.properties;
        context->driver_id = props12.driverID;
        context->driver_info = props12.driverInfo;
        if (llpcSetTooLate && props12.driverID == VK_DRIVER_ID_AMD_PROPRIETARY && context->driver_info.find("(LLPC)") == std::string::npos) {
            TORCH_WARN("torchvulkan [WARNING]: '", props.deviceName, "' compiles shaders with AMD's default compiler, not LLPC: the Vulkan driver was loaded before torchvulkan set AMD_ENABLE_LLPC=1. "
                       "That compiler sometimes miscompiles some kernels; import torchvulkan first, or set AMD_ENABLE_LLPC=1 before starting Python.");
        }

        // pipelines are pinned to the largest subgroup size unless they require another (see createPipeline); without control, kernels get the driver's default.
        // a pinned size caps a workgroup at size * maxComputeWorkgroupSubgroups, so devices where that is below the workgroups
        // we launch (lavapipe: 4 * 32) are left unpinned
        bool pinned_fits = props13.maxSubgroupSize * props13.maxComputeWorkgroupSubgroups >= props2.properties.limits.maxComputeWorkGroupInvocations;
        context->support_subgroup_control = features13.subgroupSizeControl && (props13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) && pinned_fits;
        if (context->support_subgroup_control) {
            context->min_subgroup_size = props13.minSubgroupSize;
            context->max_subgroup_size = props13.maxSubgroupSize;
        } else {
            context->min_subgroup_size = context->max_subgroup_size = subgroupProps.subgroupSize;
        }
        context->default_subgroup_size = context->max_subgroup_size;
        context->max_workgroup_subgroups = props13.maxComputeWorkgroupSubgroups;

        // subgroup reductions need arithmetic + shuffle ops available in compute shaders
        const VkSubgroupFeatureFlags requiredSubgroupOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        context->support_subgroup_arithmetic =
            (subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            (subgroupProps.supportedOperations & requiredSubgroupOps) == requiredSubgroupOps &&
            subgroupProps.subgroupSize > 0 &&
            context->support_subgroup_control;

        const VkSubgroupFeatureFlags shuffleVoteOps = VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT;
        context->support_subgroup_shuffle_vote =
            (subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            (subgroupProps.supportedOperations & shuffleVoteOps) == shuffleVoteOps;

        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);

        // every device-local heap counts: an adapter may expose more than one (e.g. two local
        // segments), and counting only the first hides the memory the driver already has.
        // The heap flags are only a hint - this driver reports no flags at all for the heap
        // whose memory types are host-visible - so the memory types decide what a heap holds.
        uint32_t shared_heap = UINT32_MAX;
        for (uint32_t i = 0; i < memProperties.memoryHeapCount; ++i)
        {
            bool local = false;
            bool shared = false;
            for (uint32_t t = 0; t < memProperties.memoryTypeCount; ++t)
            {
                if (memProperties.memoryTypes[t].heapIndex != i) continue;
                const VkMemoryPropertyFlags flags = memProperties.memoryTypes[t].propertyFlags;
                if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) local = true;
                else if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) shared = true;
            }
            if (local)
            {
                context->device_heaps.push_back({i, true});
                continue;
            }
            if (!shared) continue;
            if (shared_heap == UINT32_MAX ||
                memProperties.memoryHeaps[i].size > memProperties.memoryHeaps[shared_heap].size)
                shared_heap = i;
        }
        if (context->device_heaps.empty())
        {
            // no device-local heap at all: fall back to the first heap, as before
            context->device_heaps.push_back({0, false});
        }

        // a unified adapter also exposes its system memory as a host-visible heap; the device can
        // read and write it, so it can back a device allocation once the local heaps are full.
        // TORCHVULKAN_ALLOW_HOST_MEMORY=0 keeps device allocations on the local heaps only.
        const char* hostMemory = std::getenv("TORCHVULKAN_ALLOW_HOST_MEMORY");
        context->allow_host_memory = !(hostMemory != nullptr && (hostMemory[0] == '0' || hostMemory[0] == '\0'));
        // the staging buffers come from that heap either way, so it is tracked as a pool even
        // when the device may not allocate from it
        context->shared_heap_index = shared_heap;
        if (context->allow_host_memory && shared_heap != UINT32_MAX)
            context->device_heaps.push_back({shared_heap, false});

        // the ceilings the user set for the two pools, in bytes; 0 means "not set"
        context->vram_budget_limit = env_bytes("TORCHVULKAN_VRAM_BUDGET");
        context->shared_budget_limit = env_bytes("TORCHVULKAN_SHARED_HEAP_BUDGET");

        // the memory types of the shared system-memory heap, so an allocation can be steered
        // to it when the VRAM ceiling is reached: the host-visible types that are not
        // device-local (a device-local host-visible type is a small window onto VRAM, not
        // system memory)
        for (uint32_t t = 0; t < memProperties.memoryTypeCount; ++t)
        {
            const uint32_t heap = memProperties.memoryTypes[t].heapIndex;
            const VkMemoryPropertyFlags flags = memProperties.memoryTypes[t].propertyFlags;
            if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && heap == shared_heap)
                context->shared_memory_type_bits |= (1u << t);
        }

        devices.push_back(context);
    }
}

void VulkanContext::createDeviceWithExtensions()
{
    float priority = 1.0f;
    
    for (DeviceContext* device : devices) 
    { 
        std::vector<const char*> deviceExtensions;

        uint32_t extCount = 0;
        vkEnumerateDeviceExtensionProperties(device->physicalDevice, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> availableExts(extCount);
        vkEnumerateDeviceExtensionProperties(device->physicalDevice, nullptr, &extCount, availableExts.data());

        auto hasExt = [&](const char* name) {
            for (const auto& e : availableExts) if (strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        
        // chain of feature structs to query what the device supports; extension structs only when the extension exists
        VkPhysicalDeviceVulkan13Features supported13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceVulkan12Features supported12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        supported12.pNext = &supported13;
        VkPhysicalDeviceVulkan11Features supported11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        supported11.pNext = &supported12;
        VkPhysicalDeviceFeatures2 supportedFeatures2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        supportedFeatures2.pNext = &supported11;

        auto chainQuery = [&](auto& features) {
            features.pNext = supportedFeatures2.pNext;
            supportedFeatures2.pNext = &features;
        };

        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR supportedPipelineExec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        if (hasExt(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) chainQuery(supportedPipelineExec);
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR supportedCoopMat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        if (hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) chainQuery(supportedCoopMat);
        VkPhysicalDeviceShaderBfloat16FeaturesKHR supportedBfloat16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
        if (hasExt(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)) chainQuery(supportedBfloat16);
        VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE supportedMixedDot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE};
        if (hasExt(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME)) chainQuery(supportedMixedDot);

        // query which ones are supported
        vkGetPhysicalDeviceFeatures2(device->physicalDevice, &supportedFeatures2);

        // chain of feature structs to enable the features we want (only the ones supported by the device)
        // synchronization2 lets the dispatcher scope its barriers to the stages and accesses it actually uses
        VkPhysicalDeviceVulkan13Features enable13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        enable13.synchronization2 = VK_TRUE;
        enable13.subgroupSizeControl = supported13.subgroupSizeControl;
        enable13.computeFullSubgroups = supported13.computeFullSubgroups;
        enable13.maintenance4 = supported13.maintenance4; // Slang sizes workgroups with LocalSizeId
        VkPhysicalDeviceVulkan12Features enable12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        enable12.pNext = &enable13;
        enable12.shaderFloat16 = supported12.shaderFloat16;
        enable12.shaderInt8 = supported12.shaderInt8;
        enable12.storageBuffer8BitAccess = supported12.storageBuffer8BitAccess;
        enable12.storagePushConstant8 = supported12.storagePushConstant8; // 8-bit kernels take T-typed scalars as push constants
        enable12.scalarBlockLayout = supported12.scalarBlockLayout;
        enable12.bufferDeviceAddress = supported12.bufferDeviceAddress;
        enable12.shaderSubgroupExtendedTypes = supported12.shaderSubgroupExtendedTypes; // subgroup ops on 8/16/64-bit types for reductions
        enable12.vulkanMemoryModel = supported12.vulkanMemoryModel; // Slang's SPIR-V declares the Vulkan memory model
        enable12.vulkanMemoryModelDeviceScope = supported12.vulkanMemoryModelDeviceScope;
        VkPhysicalDeviceVulkan11Features enable11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        enable11.storageBuffer16BitAccess = supported11.storageBuffer16BitAccess;
        enable11.storagePushConstant16 = supported11.storagePushConstant16;
        enable11.pNext = &enable12;
        VkPhysicalDeviceFeatures enable10{};
        enable10.shaderFloat64 = supportedFeatures2.features.shaderFloat64;
        enable10.shaderInt64 = supportedFeatures2.features.shaderInt64;
        enable10.shaderInt16 = supportedFeatures2.features.shaderInt16;
        // no need to chain enable10 -> enable11 here as it is done in features2

        // every kernel takes its tensors as 64-bit buffer device addresses
        if (!supported12.bufferDeviceAddress || !supportedFeatures2.features.shaderInt64) {
            TORCH_WARN("torchvulkan [WARNING]: Vulkan device '", device->properties.deviceName, "' lacks bufferDeviceAddress or shaderInt64 and will be skipped.");
            device->valid = false;
            continue;
        }

        device->support_float64 = supportedFeatures2.features.shaderFloat64;
        device->support_int64 = true;
        device->support_float16 = supported12.shaderFloat16 && enable11.storageBuffer16BitAccess;
        device->support_bfloat16 = false;
        device->support_int16 = supportedFeatures2.features.shaderInt16 && enable11.storageBuffer16BitAccess;
        device->support_int8 = supported12.shaderInt8 && supported12.storageBuffer8BitAccess;
        device->support_subgroup_extended_types = supported12.shaderSubgroupExtendedTypes;

        VkPhysicalDeviceShaderBfloat16FeaturesKHR enableBfloat16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR enableCoopMatrices{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR enablePipelineExec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE enableMixedDot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE};

        if (supportedBfloat16.shaderBFloat16Type && enable11.storageBuffer16BitAccess)
        {
            device->support_bfloat16 = true;
            enableBfloat16.shaderBFloat16Type = VK_TRUE;

            if (supportedBfloat16.shaderBFloat16CooperativeMatrix && hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) && supportedCoopMat.cooperativeMatrix)
            {
                device->support_bfloat16_coopmat = true;
                enableBfloat16.shaderBFloat16CooperativeMatrix = VK_TRUE;
            }
            enableBfloat16.pNext = enable12.pNext;
            enable12.pNext = &enableBfloat16;
            deviceExtensions.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
        }

        chooseModes(*device);

        if (hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) && supportedCoopMat.cooperativeMatrix)
        {
            device->support_coopmat = true;
            enableCoopMatrices.cooperativeMatrix = VK_TRUE;
            enableCoopMatrices.pNext = enable12.pNext;
            enable12.pNext = &enableCoopMatrices;
            deviceExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

            uint32_t propertyCount = 0;
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(device->physicalDevice, &propertyCount, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> coopMatProperties(propertyCount, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(device->physicalDevice, &propertyCount, coopMatProperties.data());

            for (const VkCooperativeMatrixPropertiesKHR& property : coopMatProperties)
            {
                // matmul_coop's fragments are subgroup-scoped
                if (property.scope != VK_SCOPE_SUBGROUP_KHR) continue;

                bool uses_bfloat16 = property.AType == COMPONENT_TYPE_BFLOAT16 || property.BType == COMPONENT_TYPE_BFLOAT16 ||
                                     property.CType == COMPONENT_TYPE_BFLOAT16 || property.ResultType == COMPONENT_TYPE_BFLOAT16;
                if (uses_bfloat16 && !device->support_bfloat16_coopmat) continue;

                device->coopmat_shapes.push_back({
                    coop_component_to_scalar(property.AType), coop_component_to_scalar(property.BType),
                    coop_component_to_scalar(property.CType), coop_component_to_scalar(property.ResultType),
                    property.MSize, property.NSize, property.KSize
                });
            }
        }

        // float16 matmuls without cooperative matrices use it (matmul_dot2_main); RDNA2 runs it as v_dot2_f32_f16
        if (hasExt(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME) && supportedMixedDot.shaderMixedFloatDotProductFloat16AccFloat32 && device->support_float16)
        {
            device->support_dot2_f16_f32 = true;
            enableMixedDot.shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE;
            enableMixedDot.pNext = enable12.pNext;
            enable12.pNext = &enableMixedDot;
            deviceExtensions.push_back(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
        }

        if (hasExt(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) && supportedPipelineExec.pipelineExecutableInfo)
        {
            device->support_pipeline_statistics = true;
            enablePipelineExec.pipelineExecutableInfo = VK_TRUE;
            enablePipelineExec.pNext = enable12.pNext;
            enable12.pNext = &enablePipelineExec;
            deviceExtensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        }
        else if (enableProfiling_)
        {
            TORCH_WARN("torchvulkan [WARNING]: Vulkan device '", device->properties.deviceName, "' does not support ", VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME, "; pipeline statistics will not be reported.");
        }

        // creating the device
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = device->computeQueueFamily;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;

        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.features = enable10;
        features2.pNext = &enable11;

        // without memory budget, VMA estimates the budget as 80% of the heap size
        if (hasExt(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
        {
            device->support_memory_budget = true;
            deviceExtensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        }

        // host memory imported as a buffer, so large copies skip the staging buffer and its memcpy
        if (hasExt(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME))
        {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
            VkPhysicalDeviceVulkan11Properties props11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
            VkPhysicalDeviceVulkan13Properties props13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
            hostProps.pNext = &props11;
            props11.pNext = &props13;
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext = &hostProps;
            vkGetPhysicalDeviceProperties2(device->physicalDevice, &props2);

            VkPhysicalDeviceExternalBufferInfo bufferInfo{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
            bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bufferInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkExternalBufferProperties external{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
            vkGetPhysicalDeviceExternalBufferProperties(device->physicalDevice, &bufferInfo, &external);
            VkExternalMemoryFeatureFlags features = external.externalMemoryProperties.externalMemoryFeatures;
            bool importable = (features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) && !(features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);

            uint64_t alignment = hostProps.minImportedHostPointerAlignment;
            if (importable && alignment != 0 && (alignment & (alignment - 1)) == 0)
            {
                device->support_external_memory_host = true;
                device->host_pointer_alignment = alignment;
                device->host_import_max_size = std::min<uint64_t>(props13.maxBufferSize, props11.maxMemoryAllocationSize);
                deviceExtensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
            }
        }

        #ifdef __APPLE__
        if (hasExt("VK_KHR_portability_subset")) {
            deviceExtensions.push_back("VK_KHR_portability_subset");
        }
        #endif

        for (const char* ext: deviceExtensions) 
        {
            if (hasExt(ext)) continue;
            TORCH_WARN("torchvulkan [WARNING]: Vulkan device '", device->properties.deviceName, "' does not support required extension ", ext, " and will be skipped.");
            device->valid = false;
        }
        if (!device->valid) continue;

        VkDeviceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        createInfo.queueCreateInfoCount = 1;
        createInfo.pQueueCreateInfos = &queueInfo;
        createInfo.pNext = &features2;
        createInfo.pEnabledFeatures = VK_NULL_HANDLE;
        createInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        createInfo.ppEnabledExtensionNames = deviceExtensions.data();

        if (vkCreateDevice(device->physicalDevice, &createInfo, nullptr, &device->device) == VK_SUCCESS) {
            volkLoadDeviceTable(&device->device_table, device->device);
            device->device_table.vkGetDeviceQueue(device->device, device->computeQueueFamily, 0, &device->computeQueue);
            continue;
        }
            
        TORCH_WARN("torchvulkan [WARNING]: Failed to create a logical device for ", device->properties.deviceName, ". This device will be skipped.");
        device->valid = false;
    }
}
    
void VulkanContext::createDeviceAllocator()
{
    for (DeviceContext* device : devices) 
    {
        if (!device->valid) continue;

        VmaAllocatorCreateInfo allocatorInfo = {};
        allocatorInfo.physicalDevice = device->physicalDevice;
        allocatorInfo.device = device->device;
        allocatorInfo.instance = instance;
        allocatorInfo.vulkanApiVersion = apiVersion;
        allocatorInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        if (device->support_memory_budget) allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;

        VmaVulkanFunctions vmaFunctions = {};
        vmaFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
        vmaFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
        allocatorInfo.pVulkanFunctions = &vmaFunctions;

        if (vmaCreateAllocator(&allocatorInfo, &device->allocator) == VK_SUCCESS) 
        {
            device->cache.createPipelineCache();
            // the shader manager allocates its metadata buffer up front, so it needs the allocator
            device->shader_manager = new VulkanShaderManager(device);
            device->tuner = new Autotuner(device);
            continue;
        }

        TORCH_WARN("torchvulkan [WARNING]: Failed to create VMA allocator for ", device->properties.deviceName, ". This device will be skipped.");
        device->valid = false;
    }
}

void VulkanContext::createDeviceCommandPools()
{
    for (DeviceContext* device : devices) 
    {
        if (!device->valid) continue;

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = device->computeQueueFamily;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

        if (device->device_table.vkCreateCommandPool(device->device, &poolInfo, nullptr, &device->commandPool) == VK_SUCCESS) continue;
        TORCH_WARN("torchvulkan [WARNING]: Failed to create a command pool for ", device->properties.deviceName, ". This device will be skipped.");
        device->valid = false;
    }
}

void VulkanContext::validateDevices()
{
    std::vector<DeviceContext*> validDevices;
    validDevices.reserve(devices.size());

    for (DeviceContext* device : devices) {
        if (device->valid) validDevices.push_back(device);
        else delete device;
    }

    devices = std::move(validDevices);
    TORCH_CHECK(!devices.empty(), "torchvulkan [ERROR]: No Vulkan devices could be initialized.");
    for (size_t i = 0; i < devices.size(); i++) devices[i]->index = static_cast<c10::DeviceIndex>(i);
}

DeviceContext* VulkanContext::GetDeviceContext(c10::DeviceIndex index)
{
    if (index < 0) index = currentDeviceIndex;
    TORCH_CHECK(index >= 0 && index < static_cast<c10::DeviceIndex>(devices.size()), "torchvulkan [ERROR]: Invalid Vulkan device index ", index, ".");
    return devices[index];
}

uint64_t VulkanContext::ValidationErrorCount()
{
    return validationErrors.load();
}

bool VulkanContext::IsInBadFork()
{
    return inBadFork;
}

bool VulkanContext::IsShutDown()
{
    return contextShutDown;
}

bool VulkanContext::IsInitialized()
{
    return contextInitialized;
}

// re-registers so teardown runs before layers' own exit handlers
void VulkanContext::Shutdown()
{
#ifndef _WIN32
    static bool scheduled = false;
    if (!scheduled) std::atexit(ShutdownAtExit);
    scheduled = true;
#endif
}

void VulkanContext::createGenerators()
{
    std::vector<at::Generator> generators = VulkanGeneratorImpl::create_default_generators(devices.size());
    for (size_t i = 0; i < devices.size(); i++) devices[i]->generator = std::move(generators[i]);
}

void VulkanContext::destroy()
{
    for (DeviceContext* device : devices) device->destroy();
    if (debugMessenger != VK_NULL_HANDLE) vkDestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
    debugMessenger = VK_NULL_HANDLE;
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
}

VulkanContext::~VulkanContext()
{
    destroy();
    for (const DeviceContext* device : devices) delete device;
}