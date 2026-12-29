#include "../src/flight.hpp"
#include <iostream>
using namespace fl;
#define REQUIRE(x)                                                                                      \
    if (!(x)) {                                                                                         \
        std::cerr << "failed at line " << __LINE__;                                                     \
        return 1;                                                                                       \
    }
int main() {
    auto win = windows(1919, 1079);
    REQUIRE(win[4].x + win[4].w == 1919 && win[4].y + win[4].h == 1079)
    REQUIRE(win[1].w > win[2].x)
    for (auto v : win) {
        Transform t(v);
        REQUIRE(t.x(t.padX) == v.x && t.y(t.padY) == v.y)
        REQUIRE(t.x(t.padX + t.w) == v.x + v.w && t.y(t.padY + t.h) == v.y + v.h)
    }
    Box a{1, 2, 10, 12, .9f, 1, 0}, b = a, c = a;
    b.score = .6f;
    c.cls = 0;
    REQUIRE(iou(a, b) == 1 && nms({b, a, c}).size() == 2)
    REQUIRE(nms({b, a})[0].score == .9f)
    REQUIRE(order(priority({a}, 500, 400))[0] == 1)
    std::array<Boxes, 5> views;
    views[0] = {a};
    views[1] = {c};
    views[2] = {b};
    REQUIRE(merge(views, 2).size() == 1 && merge(views, 1).size() == 2)
    Image im{1, 1, {255, 0, 0}};
    std::vector<float> buf;
    pack(im, Transform({0, 0, 1, 1}), buf);
    REQUIRE(buf.front() == 1 && buf[side * side] == 0 && buf.back() == 0)
    return 0;
}
