// SPDX-License-Identifier: Apache-2.0
// Headless Vulkan runner: hgf_run SHADER_DIR IN.u16 W H BLACK WHITE OUT.f16 [REPEATS [BLOCK OFFSET NOISE_A NOISE_B]] (last four: HGF-U only). RGGB uint16 in, RGBA16F out.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#define CK(x) do{VkResult r_=(x); if(r_){fprintf(stderr,"%s:%d vk %d\n",#x,__LINE__,r_);exit(1);}}while(0)
static VkDevice dev; static VkPhysicalDevice pd;
static uint32_t mem(uint32_t bits,VkMemoryPropertyFlags f){VkPhysicalDeviceMemoryProperties m;vkGetPhysicalDeviceMemoryProperties(pd,&m);
 for(uint32_t i=0;i<m.memoryTypeCount;i++) if((bits>>i&1)&&(m.memoryTypes[i].propertyFlags&f)==f) return i; fprintf(stderr,"mem\n");exit(1);}
struct Img{VkImage i;VkImageView v;};
static Img img(uint32_t w,uint32_t h,VkFormat f,VkImageUsageFlags u){Img r;VkImageCreateInfo c{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};c.imageType=VK_IMAGE_TYPE_2D;c.format=f;c.extent={w,h,1};c.mipLevels=c.arrayLayers=1;c.samples=VK_SAMPLE_COUNT_1_BIT;c.usage=u;CK(vkCreateImage(dev,&c,0,&r.i));
 VkMemoryRequirements q;vkGetImageMemoryRequirements(dev,r.i,&q);VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};a.allocationSize=q.size;a.memoryTypeIndex=mem(q.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);VkDeviceMemory m;CK(vkAllocateMemory(dev,&a,0,&m));CK(vkBindImageMemory(dev,r.i,m,0));
 VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};v.image=r.i;v.viewType=VK_IMAGE_VIEW_TYPE_2D;v.format=f;v.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};CK(vkCreateImageView(dev,&v,0,&r.v));return r;}
static VkBuffer buf(size_t n,VkBufferUsageFlags u,void**p){VkBufferCreateInfo c{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};c.size=n;c.usage=u;VkBuffer b;CK(vkCreateBuffer(dev,&c,0,&b));VkMemoryRequirements q;vkGetBufferMemoryRequirements(dev,b,&q);
 VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};a.allocationSize=q.size;a.memoryTypeIndex=mem(q.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);VkDeviceMemory m;CK(vkAllocateMemory(dev,&a,0,&m));CK(vkBindBufferMemory(dev,b,m,0));CK(vkMapMemory(dev,m,0,n,0,p));return b;}
static std::vector<char> rd(const std::string&f){std::ifstream s(f,std::ios::binary);if(!s){fprintf(stderr,"open %s\n",f.c_str());exit(1);}return {std::istreambuf_iterator<char>(s),{}};}
int main(int n,char**v){ if(n<8)return 2; std::string d=v[1];uint32_t W=atoi(v[3]),H=atoi(v[4]);float bl=atof(v[5]),wh=atof(v[6]);int rep=n>8?atoi(v[8]):1;
 std::ifstream pf(d+"/passes.txt");int width,np;pf>>width>>np;std::vector<std::string> nm(np);for(auto&s:nm)pf>>s;int G=width/4;
 const char* ie[]={"VK_KHR_portability_enumeration"};VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.apiVersion=VK_API_VERSION_1_1;VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ic.pApplicationInfo=&ai;
#ifdef __APPLE__
 ic.flags=1;ic.enabledExtensionCount=1;ic.ppEnabledExtensionNames=ie;
#endif
 (void)ie;VkInstance in;CK(vkCreateInstance(&ic,0,&in));uint32_t c=1;vkEnumeratePhysicalDevices(in,&c,&pd);VkPhysicalDeviceProperties pr;vkGetPhysicalDeviceProperties(pd,&pr);
 float one=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueCount=1;qi.pQueuePriorities=&one;
 VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};f16.shaderFloat16=1;
 VkPhysicalDeviceFeatures fe{};fe.shaderStorageImageWriteWithoutFormat=0;const char* de[]={"VK_KHR_shader_float16_int8"};
 VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.pNext=&f16;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;di.pEnabledFeatures=&fe;di.enabledExtensionCount=1;di.ppEnabledExtensionNames=de;CK(vkCreateDevice(pd,&di,0,&dev));VkQueue q;vkGetDeviceQueue(dev,0,0,&q);
 uint32_t w=W/2+1,h=H/2+1; /* spare cell row/column: HGF-U odd canonical offsets */auto U=VK_IMAGE_USAGE_STORAGE_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;Img raw=img(W,H,VK_FORMAT_R16_UINT,VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT),pk=img(w,h,VK_FORMAT_R16G16B16A16_SFLOAT,U),out=img(W,H,VK_FORMAT_R16G16B16A16_SFLOAT,U|VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
 std::vector<Img> A,B,all{raw,pk,out};for(int i=0;i<G;i++){A.push_back(img(w,h,VK_FORMAT_R16G16B16A16_SFLOAT,U));B.push_back(img(w,h,VK_FORMAT_R16G16B16A16_SFLOAT,U));all.push_back(A[i]);all.push_back(B[i]);}
 void*pi,*po;VkBuffer bi=buf(size_t(W)*H*2,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,&pi),bo=buf(size_t(W)*H*8,VK_BUFFER_USAGE_TRANSFER_DST_BIT,&po);auto raw_=rd(v[2]);if(raw_.size()!=size_t(W)*H*2){fprintf(stderr,"size\n");return 1;}memcpy(pi,raw_.data(),raw_.size());
 VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};sc.addressModeU=sc.addressModeV=sc.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;VkSampler sm;CK(vkCreateSampler(dev,&sc,0,&sm));
 VkDescriptorPoolSize ps[]={{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,400},{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,400}};VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pc.maxSets=np;pc.poolSizeCount=2;pc.pPoolSizes=ps;VkDescriptorPool dp;CK(vkCreateDescriptorPool(dev,&pc,0,&dp));
 int32_t blkv=n>9?atoi(v[9]):1;
 struct Pa{VkPipeline p;VkPipelineLayout l;VkDescriptorSet s;};std::vector<Pa> P(np);
 for(int k=0;k<np;k++){std::vector<Img> si,so;auto&S=(k&1)?A:B;auto&T=(k&1)?B:A; if(k==0){si={raw};so=A;so.push_back(pk);}else if(k==np-1){si=S;si.push_back(pk);so={out};}else{si=S;so=T;}
  std::vector<VkDescriptorSetLayoutBinding> lb;std::vector<VkDescriptorImageInfo> ii;for(auto&x:si){lb.push_back({(uint32_t)lb.size(),VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_COMPUTE_BIT,0});ii.push_back({sm,x.v,VK_IMAGE_LAYOUT_GENERAL});}
  for(auto&x:so){lb.push_back({(uint32_t)lb.size(),VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1,VK_SHADER_STAGE_COMPUTE_BIT,0});ii.push_back({0,x.v,VK_IMAGE_LAYOUT_GENERAL});}
  VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};lc.bindingCount=lb.size();lc.pBindings=lb.data();VkDescriptorSetLayout sl;CK(vkCreateDescriptorSetLayout(dev,&lc,0,&sl));
  VkPushConstantRange pr_{VK_SHADER_STAGE_COMPUTE_BIT,0,32};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&sl;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&pr_;CK(vkCreatePipelineLayout(dev,&pl,0,&P[k].l));
  VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=dp;da.descriptorSetCount=1;da.pSetLayouts=&sl;CK(vkAllocateDescriptorSets(dev,&da,&P[k].s));
  for(size_t i=0;i<lb.size();i++){VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wd.dstSet=P[k].s;wd.dstBinding=i;wd.descriptorCount=1;wd.descriptorType=lb[i].descriptorType;wd.pImageInfo=&ii[i];vkUpdateDescriptorSets(dev,1,&wd,0,0);}
  auto co=rd(d+"/"+nm[k]+".spv");VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mc.codeSize=co.size();mc.pCode=(uint32_t*)co.data();VkShaderModule mo;CK(vkCreateShaderModule(dev,&mc,0,&mo));
  VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};VkSpecializationMapEntry me{0,0,4};VkSpecializationInfo spi{1,&me,4,&blkv};cp.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_COMPUTE_BIT,mo,"main",&spi};cp.layout=P[k].l;CK(vkCreateComputePipelines(dev,0,1,&cp,0,&P[k].p));}
 VkCommandPoolCreateInfo cc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cc.flags=2;VkCommandPool cpool;CK(vkCreateCommandPool(dev,&cc,0,&cpool));VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=cpool;ca.commandBufferCount=1;VkCommandBuffer cb;CK(vkAllocateCommandBuffers(dev,&ca,&cb));
 VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};qc.queryType=VK_QUERY_TYPE_TIMESTAMP;qc.queryCount=np+1;VkQueryPool qp;CK(vkCreateQueryPool(dev,&qc,0,&qp));std::vector<std::vector<double>> T(np+1);
 struct{int32_t x,y;float b,s;int32_t blk,off;float na,nb;} push{(int)w,(int)h,bl,1/(wh-bl),blkv,n>10?atoi(v[10]):0,n>11?(float)atof(v[11]):0.f,n>12?(float)atof(v[12]):0.f};
 for(int r=0;r<rep;r++){VkCommandBufferBeginInfo bg{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};CK(vkBeginCommandBuffer(cb,&bg));vkCmdResetQueryPool(cb,qp,0,np+1);
  auto bar=[&](VkAccessFlags s,VkAccessFlags t){VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER,0,s,t};vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&m,0,0,0,0);};
  if(!r){std::vector<VkImageMemoryBarrier> ib;for(auto&x:all){VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};b.newLayout=VK_IMAGE_LAYOUT_GENERAL;b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.image=x.i;b.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};ib.push_back(b);}
   vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,0,0,0,ib.size(),ib.data());VkBufferImageCopy bc{};bc.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};bc.imageExtent={W,H,1};vkCmdCopyBufferToImage(cb,bi,raw.i,VK_IMAGE_LAYOUT_GENERAL,1,&bc);}
  bar(VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,qp,0);
  for(int k=0;k<np;k++){vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,P[k].p);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,P[k].l,0,1,&P[k].s,0,0);vkCmdPushConstants(cb,P[k].l,VK_SHADER_STAGE_COMPUTE_BIT,0,32,&push);vkCmdDispatch(cb,(w+7)/8,(h+7)/8,1);bar(VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT);vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,qp,k+1);}
  if(r==rep-1){VkBufferImageCopy bc{};bc.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};bc.imageExtent={W,H,1};vkCmdCopyImageToBuffer(cb,out.i,VK_IMAGE_LAYOUT_GENERAL,bo,1,&bc);}
  CK(vkEndCommandBuffer(cb));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cb;CK(vkQueueSubmit(q,1,&si,0));CK(vkQueueWaitIdle(q));
  std::vector<uint64_t> t(np+1);CK(vkGetQueryPoolResults(dev,qp,0,np+1,t.size()*8,t.data(),8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));for(int k=0;k<np;k++)T[k].push_back((t[k+1]-t[k])*pr.limits.timestampPeriod*1e-6);T[np].push_back((t[np]-t[0])*pr.limits.timestampPeriod*1e-6);}
 printf("%s %ux%u",pr.deviceName,W,H);for(int k=0;k<=np;k++){auto&x=T[k];std::sort(x.begin(),x.end());printf(" %s=%.1f",k<np?nm[k].c_str():"TOTAL",x[x.size()/2]);if(k==np)printf(" (min %.1f) ms, %.1f ms/MP",x[0],x[x.size()/2]/(W*H*1e-6));}printf("\n");
 if(strcmp(v[7],"-")){std::ofstream o(v[7],std::ios::binary);o.write((char*)po,size_t(W)*H*8);}return 0;}
