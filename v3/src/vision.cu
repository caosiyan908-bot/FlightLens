// One pass: RGB region -> bilinear resize -> normalized, padded CHW tensor.
// Reuse the CPU transform and postprocessor to keep the backend comparison aligned.
#include "../../v2/src/flight.hpp"
#include <cuda_runtime.h>
#include <windows.h>
#include <wrl/client.h>
#include <wincodec.h>
#include <cstring>
#include <limits>
using Microsoft::WRL::ComPtr;
using namespace fl;
#define API extern "C" __declspec(dllexport)
#define CHECK(h) if (FAILED(h)) return -1

// Called from the worker thread that owns the WIC factory.
struct Reader {
    ComPtr<IWICImagingFactory> factory;
    HRESULT status;
    Reader(){
        status=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
        if(SUCCEEDED(status)||status==RPC_E_CHANGED_MODE)
            CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory));
    }
    ~Reader(){
        factory.Reset();
        if(SUCCEEDED(status)) CoUninitialize();
    }
};

API int load_rgb(const wchar_t *path,unsigned char *out,size_t capacity,int *wh){
    thread_local Reader reader;
    if (!reader.factory || !wh || !path) return -1;
    ComPtr<IWICBitmapDecoder> decoder;
    CHECK(reader.factory->CreateDecoderFromFilename(path,nullptr,GENERIC_READ,WICDecodeMetadataCacheOnDemand,&decoder));
    ComPtr<IWICBitmapFrameDecode> frame;
    CHECK(decoder->GetFrame(0,&frame));
    UINT w,h;
    CHECK(frame->GetSize(&w,&h));
    if(!w||!h||uint64_t(w)*h>60000000) return -2;
    wh[0]=int(w);wh[1]=int(h);
    if(!out||capacity<size_t(w)*h*3) return 1;
    ComPtr<IWICFormatConverter> converter;
    CHECK(reader.factory->CreateFormatConverter(&converter));
    CHECK(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB,WICBitmapDitherTypeNone,nullptr,0,WICBitmapPaletteTypeCustom));
    CHECK(converter->CopyPixels(nullptr,w*3,w*h*3,out));
    return 0;
}

__global__ void resize_region(const unsigned char *input, float *out, int width, int height,
                              int rw,int rh,int px,int py){
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    int j=int(blockIdx.y*blockDim.y+threadIdx.y);
    if(i>=640||j>=640)return;
    int dst=j*640+i;
    if(i<px||j<py||i>=rw+px||j>=rh+py){
        for(int c=0;c<3;++c)out[dst+c*640*640]=114.f/255.f;
        return;
    }
    float x=fminf(float(width-1),fmaxf(0.f,(i-px+.5f)*width/rw-.5f));
    float y=fminf(float(height-1),fmaxf(0.f,(j-py+.5f)*height/rh-.5f));
    const int x0=int(x),y0=int(y),x1=min(x0+1,width-1),y1=min(y0+1,height-1);
    const float fx=x-x0,fy=y-y0;
    const unsigned char *a=input+3*y0*width,*b=input+3*y1*width;
    #pragma unroll
    for(int c=0;c<3;++c){
        float p=a[3*x0+c]*(1-fx)+a[3*x1+c]*fx;
        float q=b[3*x0+c]*(1-fx)+b[3*x1+c]*fx;
        out[dst+c*640*640]=(p*(1-fy)+q*fy)/255.f;
    }
}

static bool valid(int w,int h,int view){
    return w>0 && h>0 && int64_t(w)*h<=60000000 && view>=0 && view<=4;
}

API int prepare_gpu(const unsigned char *host,unsigned char *device,float *output,int w,int h,
                    int view,cudaStream_t stream){
    if(!valid(w,h,view)||!host||!device||!output) return -1;
    const View v=windows(w,h)[view];
    Transform t(v);
    auto code=cudaMemcpy2DAsync(device,v.w*3,host+3*(v.y*w+v.x),w*3,v.w*3,v.h,
                                cudaMemcpyHostToDevice,stream);
    if(code!=cudaSuccess)return int(code);
    resize_region<<<dim3(40,40),dim3(16,16),0,stream>>>(device,output,v.w,v.h,t.w,t.h,t.padX,t.padY);
    return int(cudaGetLastError());
}

API int prepare_cpu(const unsigned char *host,float *out,int w,int h,int view){
    if(!valid(w,h,view)||!host||!out)return -1;
    try{
        Image im{w,h,std::vector<unsigned char>(host,host+3*w*h)};
        std::vector<float> v;
        pack(im,Transform(windows(w,h)[view]),v);
        std::memcpy(out,v.data(),v.size()*sizeof(float));
        return 0;
    }catch(...){return -2;}
}

API int post(const float *raw,int w,int h,int view,float *out,float *priority_out){
    if(!valid(w,h,view)||!raw||!out||!priority_out)return -1;
    try{
        for(int i=0;i<6*anchors;i++) if(!std::isfinite(raw[i]))return -3;
        auto boxes=decode(raw,Transform(windows(w,h)[view]),view,view?.1f:.025f,2);
        auto ranks=priority(boxes,w,h);
        std::copy(ranks.begin(),ranks.end(),priority_out);
        for(auto &b:boxes){
            *out++=b.x; *out++=b.y; *out++=b.r; *out++=b.b;
            *out++=b.score; *out++=float(b.cls); *out++=float(b.source);
        }
        return int(boxes.size());
    }catch(...){return -2;}
}
