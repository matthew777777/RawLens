// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Vulkan side of the LTM grid benchmark: AHardwareBuffers shared with GLES, sync fds both ways.
#define VK_USE_PLATFORM_ANDROID_KHR
#include <android/hardware_buffer.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <jni.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); abort(); } } while (0)
static VkDevice dev; static VkPhysicalDevice phy; static VkQueue q; static uint32_t fam;
static VkPhysicalDeviceMemoryProperties mp; static float tsPeriod;
static VkCommandBuffer cb; static VkFence fence; static VkSemaphore waitSem, doneSem; static VkQueryPool qp;
static VkPipeline pipes[3]; static VkPipelineLayout pl; static VkDescriptorSet ds;
static VkBuffer hist, tmpb; static VkImage img;
static AHardwareBuffer *ahIn, *ahCurve, *ahWin, *ahAb;
static PFN_vkImportSemaphoreFdKHR importFd; static PFN_vkGetSemaphoreFdKHR getFd;
static PFN_vkGetAndroidHardwareBufferPropertiesANDROID ahbProps;
static uint32_t memType(uint32_t bits, VkMemoryPropertyFlags f) {
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & f) == f) return i;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if (bits >> i & 1) return i;
  abort();
}
static VkBuffer buffer(VkDeviceSize n) {
  VkBufferCreateInfo c{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; c.size = n;
  c.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer b; CK(vkCreateBuffer(dev, &c, nullptr, &b));
  VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, b, &r);
  VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; a.allocationSize = r.size;
  a.memoryTypeIndex = memType(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &a, nullptr, &m)); CK(vkBindBufferMemory(dev, b, m, 0)); return b;
}
static AHardwareBuffer* blob(uint32_t n) {
  AHardwareBuffer_Desc d{}; d.width = n; d.height = 1; d.layers = 1; d.format = AHARDWAREBUFFER_FORMAT_BLOB;
  d.usage = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER | AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY | AHARDWAREBUFFER_USAGE_CPU_READ_RARELY;
  AHardwareBuffer* b = nullptr; if (AHardwareBuffer_allocate(&d, &b)) abort(); return b;
}
static VkDeviceMemory importMem(AHardwareBuffer* h, VkBuffer b, VkImage i) {
  VkAndroidHardwareBufferPropertiesANDROID p{VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
  CK(ahbProps(dev, h, &p));
  VkMemoryDedicatedAllocateInfo de{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO}; de.image = i; de.buffer = i ? VK_NULL_HANDLE : b;
  VkImportAndroidHardwareBufferInfoANDROID im{VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, &de, h};
  VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &im}; a.allocationSize = p.allocationSize;
  a.memoryTypeIndex = memType(p.memoryTypeBits, 0);
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &a, nullptr, &m)); return m;
}
static VkBuffer shared(AHardwareBuffer* h, VkDeviceSize n) {
  VkExternalMemoryBufferCreateInfo e{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID};
  VkBufferCreateInfo c{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &e}; c.size = n; c.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  VkBuffer b; CK(vkCreateBuffer(dev, &c, nullptr, &b)); CK(vkBindBufferMemory(dev, b, importMem(h, b, VK_NULL_HANDLE), 0)); return b;
}
static PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC ncb; static PFNGLBUFFERSTORAGEEXTERNALEXTPROC bse;
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LtmRouteBench_glBlob(JNIEnv*, jclass, jint target, jint which, jint bytes) {
  AHardwareBuffer* h = which == 0 ? ahIn : which == 1 ? ahCurve : ahWin;
  bse(target, 0, bytes, ncb(h), GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_DYNAMIC_STORAGE_BIT_EXT);
}
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LtmRouteBench_glImage(JNIEnv*, jclass) {
  auto mk = (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
  auto tg = (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress("glEGLImageTargetTexture2DOES");
  EGLint at[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
  EGLImageKHR im = mk(eglGetCurrentDisplay(), EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, ncb(ahAb), at);
  if (!im) { fprintf(stderr, "no EGLImage\n"); abort(); } tg(GL_TEXTURE_2D, im);
}
extern "C" JNIEXPORT jstring JNICALL Java_com_matthew_rawlens_LtmRouteBench_init(JNIEnv* e, jclass, jstring dir, jint w, jint h, jint winBytes) {
  const char* d = e->GetStringUTFChars(dir, nullptr); std::string base(d);
  ncb = (PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC)eglGetProcAddress("eglGetNativeClientBufferANDROID");
  bse = (PFNGLBUFFERSTORAGEEXTERNALEXTPROC)eglGetProcAddress("glBufferStorageExternalEXT");
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ic.pApplicationInfo = &ai;
  VkInstance in; CK(vkCreateInstance(&ic, nullptr, &in)); uint32_t n = 1; vkEnumeratePhysicalDevices(in, &n, &phy);
  VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(phy, &pp); tsPeriod = pp.limits.timestampPeriod;
  vkGetPhysicalDeviceMemoryProperties(phy, &mp);
  uint32_t qn = 8; VkQueueFamilyProperties qf[8]; vkGetPhysicalDeviceQueueFamilyProperties(phy, &qn, qf);
  for (fam = 0; fam < qn && !(qf[fam].queueFlags & VK_QUEUE_COMPUTE_BIT); fam++);
  float pr = 1; VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qc.queueFamilyIndex = fam; qc.queueCount = 1; qc.pQueuePriorities = &pr;
  const char* ex[] = {"VK_ANDROID_external_memory_android_hardware_buffer", "VK_EXT_queue_family_foreign", "VK_KHR_external_semaphore_fd"};
  VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.queueCreateInfoCount = 1; dc.pQueueCreateInfos = &qc; dc.enabledExtensionCount = 3; dc.ppEnabledExtensionNames = ex;
  CK(vkCreateDevice(phy, &dc, nullptr, &dev)); vkGetDeviceQueue(dev, fam, 0, &q);
  importFd = (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(dev, "vkImportSemaphoreFdKHR");
  getFd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(dev, "vkGetSemaphoreFdKHR");
  ahbProps = (PFN_vkGetAndroidHardwareBufferPropertiesANDROID)vkGetDeviceProcAddr(dev, "vkGetAndroidHardwareBufferPropertiesANDROID");
  ahIn = blob(w * h * 8); ahCurve = blob(64); ahWin = blob(winBytes);
  AHardwareBuffer_Desc id{}; id.width = w; id.height = h; id.layers = 1; id.format = AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT;
  id.usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
  if (AHardwareBuffer_allocate(&id, &ahAb)) { fprintf(stderr, "image AHB refused\n"); abort(); }
  VkBuffer bi = shared(ahIn, w * h * 8), bc = shared(ahCurve, 64), bw = shared(ahWin, winBytes);
  tmpb = buffer(w * h * 8); hist = buffer(5120 * 4);
  VkExternalMemoryImageCreateInfo ei{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID};
  VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &ei}; ii.imageType = VK_IMAGE_TYPE_2D; ii.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  ii.extent = {(uint32_t)w, (uint32_t)h, 1}; ii.mipLevels = ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT; ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  CK(vkCreateImage(dev, &ii, nullptr, &img)); CK(vkBindImageMemory(dev, img, importMem(ahAb, VK_NULL_HANDLE, img), 0));
  VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO}; iv.image = img; iv.viewType = VK_IMAGE_VIEW_TYPE_2D; iv.format = ii.format; iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VkImageView view; CK(vkCreateImageView(dev, &iv, nullptr, &view));
  VkDescriptorSetLayoutBinding lb[6]{}; for (int i = 0; i < 6; i++) lb[i] = {(uint32_t)i, i == 5 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; lc.bindingCount = 6; lc.pBindings = lb; VkDescriptorSetLayout dl; CK(vkCreateDescriptorSetLayout(dev, &lc, nullptr, &dl));
  VkPipelineLayoutCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pc.setLayoutCount = 1; pc.pSetLayouts = &dl; CK(vkCreatePipelineLayout(dev, &pc, nullptr, &pl));
  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dp.maxSets = 1; dp.poolSizeCount = 2; dp.pPoolSizes = ps; VkDescriptorPool pool; CK(vkCreateDescriptorPool(dev, &dp, nullptr, &pool));
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; da.descriptorPool = pool; da.descriptorSetCount = 1; da.pSetLayouts = &dl; CK(vkAllocateDescriptorSets(dev, &da, &ds));
  VkDescriptorBufferInfo bs[5] = {{bi, 0, VK_WHOLE_SIZE}, {tmpb, 0, VK_WHOLE_SIZE}, {hist, 0, VK_WHOLE_SIZE}, {bc, 0, VK_WHOLE_SIZE}, {bw, 0, VK_WHOLE_SIZE}};
  VkDescriptorImageInfo di{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL}; VkWriteDescriptorSet wr[6]{};
  for (int i = 0; i < 6; i++) { wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet = ds; wr[i].dstBinding = i; wr[i].descriptorCount = 1; wr[i].descriptorType = lb[i].descriptorType; if (i < 5) wr[i].pBufferInfo = &bs[i]; else wr[i].pImageInfo = &di; }
  vkUpdateDescriptorSets(dev, 6, wr, 0, nullptr);
  for (int i = 0; i < 3; i++) {
    std::string path = base + "/grid" + char('0' + i) + ".spv"; FILE* f = fopen(path.c_str(), "rb"); if (!f) abort(); std::vector<uint32_t> c(1 << 16); size_t len = fread(c.data(), 1, c.size() * 4, f); fclose(f);
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; sm.codeSize = len; sm.pCode = c.data(); VkShaderModule m; CK(vkCreateShaderModule(dev, &sm, nullptr, &m));
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cp.layout = pl; cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
    CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipes[i]));
  }
  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cpi.queueFamilyIndex = fam; VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpi, nullptr, &cp));
  VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = cp; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1; CK(vkAllocateCommandBuffers(dev, &ca, &cb));
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; fi.flags = VK_FENCE_CREATE_SIGNALED_BIT; CK(vkCreateFence(dev, &fi, nullptr, &fence));
  VkExportSemaphoreCreateInfo xs{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, nullptr, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
  VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; CK(vkCreateSemaphore(dev, &si, nullptr, &waitSem)); si.pNext = &xs; CK(vkCreateSemaphore(dev, &si, nullptr, &doneSem));
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2; CK(vkCreateQueryPool(dev, &qi, nullptr, &qp));
  e->ReleaseStringUTFChars(dir, d); return e->NewStringUTF(pp.deviceName);
}
static EGLSyncKHR mkSync(int fd) {
  static auto f = (PFNEGLCREATESYNCKHRPROC)eglGetProcAddress("eglCreateSyncKHR");
  EGLint at[] = {EGL_SYNC_NATIVE_FENCE_FD_ANDROID, fd, EGL_NONE}; return f(eglGetCurrentDisplay(), EGL_SYNC_NATIVE_FENCE_ANDROID, fd < 0 ? nullptr : at);
}
/** GL work so far -> Vulkan grid -> GL waits for it on the GPU. No CPU wait. */
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LtmRouteBench_vulkanSolve(JNIEnv*, jclass, jint w, jint h) {
  static auto dup = (PFNEGLDUPNATIVEFENCEFDANDROIDPROC)eglGetProcAddress("eglDupNativeFenceFDANDROID");
  static auto des = (PFNEGLDESTROYSYNCKHRPROC)eglGetProcAddress("eglDestroySyncKHR");
  static auto wt = (PFNEGLWAITSYNCKHRPROC)eglGetProcAddress("eglWaitSyncKHR");
  EGLDisplay dpy = eglGetCurrentDisplay(); EGLSyncKHR s = mkSync(-1); glFlush(); int fd = dup(dpy, s); des(dpy, s);
  if (fd < 0) { fprintf(stderr, "no fence fd\n"); abort(); }
  CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX)); CK(vkResetFences(dev, 1, &fence));
  VkImportSemaphoreFdInfoKHR im{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR}; im.semaphore = waitSem; im.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT; im.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT; im.fd = fd; CK(importFd(dev, &im));
  VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; b.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; CK(vkBeginCommandBuffer(cb, &b));
  vkCmdResetQueryPool(cb, qp, 0, 2); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
  VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}; ib.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT; ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; ib.newLayout = VK_IMAGE_LAYOUT_GENERAL; ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; ib.image = img; ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vkCmdFillBuffer(cb, hist, 0, VK_WHOLE_SIZE, 0);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 1, &ib);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
  for (int i = 0; i < 3; i++) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[i]);
    if (i < 2) vkCmdDispatch(cb, (w + 63) / 64, h, 1); else vkCmdDispatch(cb, 1, 1, 1);
    if (i < 2) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
  VkImageMemoryBarrier ob = ib; ob.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; ob.dstAccessMask = 0; ob.oldLayout = ob.newLayout = VK_IMAGE_LAYOUT_GENERAL; ob.srcQueueFamilyIndex = fam; ob.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &ob);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1); CK(vkEndCommandBuffer(cb));
  VkPipelineStageFlags st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; VkSubmitInfo su{VK_STRUCTURE_TYPE_SUBMIT_INFO}; su.waitSemaphoreCount = 1; su.pWaitSemaphores = &waitSem; su.pWaitDstStageMask = &st; su.commandBufferCount = 1; su.pCommandBuffers = &cb; su.signalSemaphoreCount = 1; su.pSignalSemaphores = &doneSem;
  CK(vkQueueSubmit(q, 1, &su, fence));
  VkSemaphoreGetFdInfoKHR gi{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, nullptr, doneSem, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT}; int out = -1; CK(getFd(dev, &gi, &out));
  if (out >= 0) { EGLSyncKHR w2 = mkSync(out); wt(dpy, w2, 0); des(dpy, w2); }
}
/** GPU ms of the last Vulkan grid solve. */
extern "C" JNIEXPORT jdouble JNICALL Java_com_matthew_rawlens_LtmRouteBench_vulkanGpuMs(JNIEnv*, jclass) {
  vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX); uint64_t t[2]; vkGetQueryPoolResults(dev, qp, 0, 2, 16, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT); return (t[1] - t[0]) * (double)tsPeriod / 1e6;
}
