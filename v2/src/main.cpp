#include "flight.hpp"
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <onnxruntime_cxx_api.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
using Microsoft::WRL::ComPtr;
using namespace fl;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void check(HRESULT h) {
    if (FAILED(h))
        throw std::runtime_error("WIC/COM error " + std::to_string(h));
}
Image read(IWICImagingFactory *factory, const fs::path &p) {
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(p.c_str(), nullptr, GENERIC_READ,
                                             WICDecodeMetadataCacheOnDemand, &decoder));
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, &frame));
    ComPtr<IWICFormatConverter> converter;
    check(factory->CreateFormatConverter(&converter));
    check(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                                nullptr, 0, WICBitmapPaletteTypeCustom));
    UINT w, h;
    check(converter->GetSize(&w, &h));
    if (!w || !h || uint64_t(w) * h > 60000000)
        throw std::runtime_error("Image outside 1..60MP");
    Image im{int(w), int(h), std::vector<unsigned char>(3 * w * h)};
    check(converter->CopyPixels(nullptr, w * 3, 3 * w * h, im.rgb.data()));
    return im;
}
class Runner {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "flightlens"};
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Session session{nullptr};
    std::vector<float> buf;
    int classes;

  public:
    Runner(const fs::path &path, int threads) {
        Ort::SessionOptions opt;
        opt.SetIntraOpNumThreads(threads);
        opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, path.c_str(), opt);
        const auto shape = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size()!=3 || shape[0]!=1 || shape[2]!=8400 ||
            (shape[1]!=6 && shape[1]!=84))
            throw std::runtime_error("Expected raw YOLO [1,6|84,8400]");
        classes = int(shape[1])-4;
    }
    Boxes predict(const Image &im, int view) {
        const Transform t(windows(im.w, im.h)[view]);
        pack(im, t, buf);
        const int64_t dims[] = {1, 3, side, side};
        auto input = Ort::Value::CreateTensor<float>(cpu, buf.data(), buf.size(), dims, 4);
        const char *inputs[] = {"images"}, *outputs[] = {"output0"};
        auto values = session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, 1);
        return decode(values[0].GetTensorData<float>(), t, view, view == 0 ? .025f : .10f, classes);
    }
};
void boxes(std::ostream &os, const Boxes &v) {
    os << "[";
    for (size_t i = 0; i < v.size(); i++) {
        const auto &a = v[i];
        if (i)
            os << ",";
        os << "[" << a.x << "," << a.y << "," << a.r << "," << a.b << "," << a.score << "," << a.cls
           << "," << a.source << "]";
    }
    os << "]";
}
std::string filename(const fs::path &p) {
    std::string s;
    for (char c : p.stem().u8string()) {
        if (c == '"' || c == '\\')
            s += '\\';
        if ((unsigned char)c >= 32)
            s += c;
    }
    return s;
}
int wmain(int argc, wchar_t **argv) {
    try {
        if (argc < 5 || argc > 7) {
            std::cerr
                << "flightlens MODEL IMAGE_OR_DIR OUTPUT.jsonl BUDGET(0..4) [THREADS=4] [LIMIT=0]\n";
            return 2;
        }
        // Sparse second pass. Join by stem and verify dimensions in the caller.
        // Each row is two quadrant IDs followed by a UTF-8 absolute image path.
        if (argc >= 6 && std::wstring(argv[4]) == L"tiles") {
            const fs::path dest(argv[3]);
            if (dest.extension()!=L".jsonl" || fs::exists(dest))
                throw std::runtime_error("Supply a NEW .jsonl path");
            std::ifstream plan{fs::path(argv[2])};
            int threads = std::stoi(argv[5]);
            if (!plan || threads < 1 || threads>64)
                throw std::runtime_error("Invalid schedule or threads");
            check(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
            ComPtr<IWICImagingFactory> decoder;
            check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_PPV_ARGS(&decoder)));
            Runner net(argv[1], threads);
            std::ofstream os(dest);
            os.exceptions(std::ios::badbit | std::ios::failbit);
            os << std::setprecision(9);
            std::string line;
            size_t rows=0;
            while (std::getline(plan,line)) {
                if (line.size()<5 || line[1]!=' ' || line[3]!=' ')
                    throw std::runtime_error("Invalid schedule row");
                int a=line[0]-'0', b=line[2]-'0';
                if (a<1 || a>4 || b<1 || b>4 || a==b)
                    throw std::runtime_error("Invalid quadrant IDs");
                auto path=fs::u8path(line.substr(4));
                auto im=read(decoder.Get(),path);
                os << "{\"id\":\"" << filename(path) << "\",\"wh\":[" << im.w << "," << im.h
                   << "],\"tiles\":[";
                boxes(os,net.predict(im,a));
                os << ",";
                boxes(os,net.predict(im,b));
                os << "]}\n";
                if (++rows%100 == 0) std::cerr << rows << " refined\n";
            }
            if (rows==0 || plan.bad()) throw std::runtime_error("Unreadable or empty schedule");
            return 0;
        }
        int budget = std::stoi(argv[4]), threads = argc > 5 ? std::stoi(argv[5]) : 4,
            limit = argc > 6 ? std::stoi(argv[6]) : 0;
        if (budget < 0 || budget > 4 || threads < 1 || threads > 64 || limit < 0)
            throw std::runtime_error("Invalid settings");
        const fs::path src(argv[2]), dest(argv[3]);
        if (dest.extension() != L".jsonl" || fs::exists(dest))
            throw std::runtime_error("Supply a NEW .jsonl path");
        std::vector<fs::path> paths;
        if (fs::is_directory(src)) {
            for (auto &f : fs::directory_iterator(src)) {
                auto ext = f.path().extension().wstring();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
                if (f.is_regular_file() && (ext == L".jpg" || ext == L".jpeg" || ext == L".png"))
                    paths.push_back(f.path());
            }
            std::sort(paths.begin(), paths.end());
        } else
            paths.push_back(src);
        if (paths.empty())
            throw std::runtime_error("No images");
        if (limit > 0 && size_t(limit) < paths.size())
            paths.resize(limit);
        check(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
        ComPtr<IWICImagingFactory> decoder;
        check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                               IID_PPV_ARGS(&decoder)));
        Runner net(argv[1], threads);
        auto warm = read(decoder.Get(), paths[0]);
        for (int i = 0; i < 5; i++)
            net.predict(warm, 0);
        std::ofstream os(dest);
        os.exceptions(std::ios::badbit | std::ios::failbit);
        os << std::setprecision(9);
        int count = 0;
        for (auto &path : paths) {
            auto start = Clock::now();
            auto im = read(decoder.Get(), path);
            auto ready = Clock::now();
            std::array<Boxes, 5> views;
            views[0] = net.predict(im, 0);
            auto rank = priority(views[0], im.w, im.h);
            auto ids = order(rank);
            int mask = 0;
            for (int i = 0; i < budget; i++) {
                int k = ids[i];
                mask |= 1 << (k - 1);
                views[k] = net.predict(im, k);
            }
            auto final = merge(views, mask);
            double process = elapsed(ready), total = elapsed(start);
            os << "{\"id\":\"" << filename(path) << "\",\"wh\":[" << im.w << "," << im.h
               << "],\"ms\":" << process << ",\"total_ms\":" << total << ",\"mask\":" << mask
               << ",\"priority\":[";
            for (int i = 0; i < 4; i++)
                os << (i ? "," : "") << rank[i];
            os << "],\"views\":[";
            for (int i = 0; i < 5; i++) {
                if (i)
                    os << ",";
                boxes(os, views[i]);
            }
            os << "],\"boxes\":";
            boxes(os, final);
            os << "}\n";
            if (++count % 25 == 0 || size_t(count) == paths.size()) {
                os.flush();
                std::cerr << count << "/" << paths.size() << " frames\n";
            }
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
