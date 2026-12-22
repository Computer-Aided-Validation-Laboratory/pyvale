#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#include "rteigentypes.h"
#include "rtray.h"
#include "rtrayintersection.h"

static thread_local bool g_count = false;
static thread_local size_t g_allocs = 0;

void* operator new(size_t sz) {
    if (g_count) ++g_allocs;
    void* ptr = std::malloc(sz ? sz : 1);
    if (!ptr) throw std::bad_alloc();
    return ptr;
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }

#ifdef __GLIBC__
extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void __libc_free(void*);
}
extern "C" void* malloc(size_t sz) {
    if (g_count) ++g_allocs;
    return __libc_malloc(sz);
}
extern "C" void* calloc(size_t n, size_t sz) {
    if (g_count) ++g_allocs;
    return __libc_calloc(n, sz);
}
extern "C" void* realloc(void* p, size_t sz) {
    if (g_count) ++g_allocs;
    return __libc_realloc(p, sz);
}
extern "C" void free(void* p) { __libc_free(p); }
#endif

static std::vector<double> make_leaf(const std::vector<double>& base, int n) {
    std::vector<double> out;
    out.reserve(base.size() * n);
    for (int i = 0; i < n; ++i) {
        for (size_t k = 0; k < base.size(); ++k) {
            out.push_back(base[k] + ((k % 3 == 2) ? 0.1 * i : 0.0));
        }
    }
    return out;
}

template <typename Fn>
static int check_zero_alloc(const char* name, Fn&& fn) {
    fn();  // warm-up
    Eigen::internal::set_is_malloc_allowed(false);
    g_allocs = 0;
    g_count = true;
    fn();
    g_count = false;
    Eigen::internal::set_is_malloc_allowed(true);
    if (g_allocs != 0) {
        std::fprintf(stderr, "FAIL %s: %zu allocations\n", name, g_allocs);
        return 1;
    }
    return 0;
}

int main() {
    // Positive control: verify allocation hook is active
    g_allocs = 0;
    g_count = true;
    volatile int n = 8;
    EiVectorD3d probe(n, 3);
    probe.setZero();
    g_count = false;
    if (g_allocs == 0) {
        std::fprintf(stderr, "FAIL pos_control: hook did not observe alloc\n");
        return 1;
    }

    Ray hit(EiVector3d(0.0, 0.0, 0.0), EiVector3d(0.0, 0.0, 1.0));
    Ray miss(EiVector3d(10.0, 10.0, 0.0), EiVector3d(0.0, 0.0, 1.0));

    auto tri3 = make_leaf({-1,-1,1, 1,-1,1, 0,1,1}, 5);
    auto quad4 = make_leaf({-1,-1,1, 1,-1,1, 1,1,1, -1,1,1}, 4);
    auto tri6 = make_leaf({-1,-1,1, 1,-1,1, 0,1,1, 0,-1,1, 0.5,0,1, -0.5,0,1}, 4);
    auto quad8 = make_leaf({-1,-1,1, 1,-1,1, 1,1,1, -1,1,1, 0,-1,1, 1,0,1, 0,1,1, -1,0,1}, 4);
    auto quad9 = make_leaf({-1,-1,1, 1,-1,1, 1,1,1, -1,1,1, 0,-1,1, 1,0,1, 0,1,1, -1,0,1, 0,0,1}, 4);

    int rc = 0;
    rc |= check_zero_alloc("tri3_hit", [&] { (void)intersect_bvh_tri3(hit, tri3, 4, 0); });
    rc |= check_zero_alloc("tri3_chunk", [&] { (void)intersect_bvh_tri3(hit, tri3, 1, 4); });
    rc |= check_zero_alloc("tri3_miss", [&] { (void)intersect_bvh_tri3(miss, tri3, 4, 0); });
    rc |= check_zero_alloc("quad4_hit", [&] { (void)intersect_bvh_quad4(hit, quad4, 4, 0); });
    rc |= check_zero_alloc("quad4_miss", [&] { (void)intersect_bvh_quad4(miss, quad4, 4, 0); });
    rc |= check_zero_alloc("tri6_hit", [&] { (void)intersect_bvh_tri6(hit, tri6, 4, 0); });
    rc |= check_zero_alloc("quad8_hit", [&] { (void)intersect_bvh_quad8(hit, quad8, 4, 0); });
    rc |= check_zero_alloc("quad9_hit", [&] { (void)intersect_bvh_quad9(hit, quad9, 4, 0); });
    return rc;
}
