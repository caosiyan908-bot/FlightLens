#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <numeric>
#include <stdexcept>

namespace fl {
constexpr int side = 640, anchors = 8400;
struct Box {
    float x, y, r, b, score;
    int cls, source;
};
struct View {
    int x, y, w, h;
};
struct Image {
    int w, h;
    std::vector<unsigned char> rgb;
};
using Boxes = std::vector<Box>;
inline float area(const Box &a) { return (a.r - a.x) * (a.b - a.y); }
inline float iou(const Box &a, const Box &b) {
    const float intersection = std::max(0.f, std::min(a.r, b.r) - std::max(a.x, b.x)) *
                               std::max(0.f, std::min(a.b, b.b) - std::max(a.y, b.y));
    return intersection / std::max(1e-6f, area(a) + area(b) - intersection);
}
inline Boxes nms(Boxes v, float threshold = .5f) {
    std::stable_sort(v.begin(), v.end(), [](auto &a, auto &b) { return a.score > b.score; });
    Boxes keep;
    for (const auto &b : v) {
        bool dup = false;
        for (const auto &a : keep)
            if (a.cls == b.cls && iou(a, b) > threshold) {
                dup = true;
                break;
            }
        if (!dup)
            keep.push_back(b);
    }
    return keep;
}
// Full frame first, then four overlapping windows in reading order.
inline std::array<View, 5> windows(int w, int h) {
    const int a = (w * 56 + 99) / 100, c = (h * 56 + 99) / 100;
    return {{{0, 0, w, h}, {0, 0, a, c}, {w - a, 0, a, c}, {0, h - c, a, c}, {w - a, h - c, a, c}}};
}
struct Transform {
    View v;
    int w, h, padX, padY;
    explicit Transform(View box) : v(box) {
        double scale = double(side) / std::max(v.w, v.h);
        w = std::max(1, int(std::round(v.w * scale)));
        h = std::max(1, int(std::round(v.h * scale)));
        padX = (side - w) / 2;
        padY = (side - h) / 2;
    }
    float x(float u) const { return (u - padX) * v.w / w + v.x; }
    float y(float u) const { return (u - padY) * v.h / h + v.y; }
};
// Fused RGB bilinear sampling, letterbox, normalization and CHW layout.
inline void pack(const Image &im, const Transform &t, std::vector<float> &buf) {
    buf.assign(3 * side * side, 114.f / 255);
    const auto &v = t.v;
    std::array<int, side> lo{}, hi{};
    std::array<float, side> fx{};
    for (int i = 0; i < t.w; i++) {
        float x = std::clamp((i + .5f) * v.w / t.w - .5f, 0.f, float(v.w - 1));
        lo[i] = 3 * (int(x) + v.x);
        hi[i] = 3 * (std::min(int(x) + 1, v.w - 1) + v.x);
        fx[i] = x - int(x);
    }
    for (int j = 0; j < t.h; j++) {
        float y = std::clamp((j + .5f) * v.h / t.h - .5f, 0.f, float(v.h - 1)), dy = y - int(y);
        auto a = im.rgb.data() + 3 * im.w * (v.y + int(y));
        auto b = im.rgb.data() + 3 * im.w * (v.y + std::min(int(y) + 1, v.h - 1));
        for (int i = 0; i < t.w; i++)
            for (int k = 0; k < 3; k++) {
                float p = a[lo[i] + k] * (1 - fx[i]) + a[hi[i] + k] * fx[i];
                float q = b[lo[i] + k] * (1 - fx[i]) + b[hi[i] + k] * fx[i];
                buf[k * side * side + (j + t.padY) * side + i + t.padX] = (p + (q - p) * dy) / 255;
            }
    }
}
inline Boxes decode(const float *pred, const Transform &t, int src, float floor, int classes) {
    Boxes out;
    const View &v = t.v;
    for (int i = 0; i < anchors; i++) {
        auto at = [&](int ch) { return pred[ch * anchors + i]; };
        // For COCO take the global argmax before restricting to target classes.
        float score = classes == 2 ? std::max(at(4), at(5)) :
                                     std::max({at(4), at(6), at(9), at(11)});
        if (score < floor)
            continue;
        int label = 0;
        for (int c = 1; c < classes; c++)
            if (at(c + 4) > at(label + 4))
                label = c;
        if (classes == 80 && label != 0 && label != 2 && label != 5 && label != 7)
            continue;
        float x = t.x(at(0)), y = t.y(at(1)), w = at(2) * v.w / t.w, h = at(3) * v.h / t.h;
        if (x < v.x || x >= v.x + v.w || y < v.y || y >= v.y + v.h)
            continue;
        Box box{std::max(float(v.x), x - w / 2),
                std::max(float(v.y), y - h / 2),
                std::min(float(v.x + v.w), x + w / 2),
                std::min(float(v.y + v.h), y + h / 2),
                score,
                int(label != 0),
                src};
        if (area(box) > 1)
            out.push_back(box);
    }
    return nms(out);
}
// Count weak but localized evidence once per quadrant, before any tile runs.
// Size is relative to the network's full-image input, not to the evaluation labels.
inline std::array<float, 4> priority(const Boxes &full, int w, int h) {
    std::array<float, 4> rank{};
    for (auto &a : full) {
        int q = (a.x + a.r >= w) + 2 * (a.y + a.b >= h);
        float span = std::sqrt(area(a)) * side / std::max(w, h);
        float sizeWeight = std::min(1.f, 24.f / std::max(1.f, span));
        float uncertainty = std::min(1.f, a.score / .12f) * (1.f - .75f * a.score);
        rank[q] += sizeWeight * uncertainty;
    }
    return rank;
}
inline std::array<int, 4> order(const std::array<float, 4> &rank) {
    std::array<int, 4> ids{1, 2, 3, 4};
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return rank[a - 1] > rank[b - 1]; });
    return ids;
}
inline Boxes merge(const std::array<Boxes, 5> &detections, int mask, float conf = .25f) {
    Boxes out;
    for (int k = 0; k <= 4; k++)
        if (!k || (mask & (1 << (k - 1)))) {
            for (auto b : detections[k])
                if (b.score >= conf)
                    out.push_back(b);
        }
    return nms(out);
}
} // namespace fl
