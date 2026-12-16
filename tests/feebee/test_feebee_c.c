/* Standalone C smoke test for the Feebee shared library.
 * Build and run from the PyVale repository root.
 *
 *   cmake -S . -B build-feebee -DPYVALE_FEEBEE_C_ONLY=ON -DPYVALE_FEEBEE_BUILD_TESTS=ON
 *   cmake --build build-feebee --config Release --target feebee_c_smoke
 *   ctest --test-dir build-feebee -C Release -R '^feebee_c_smoke$' --output-on-failure
 *
 * Building the test also builds the Feebee shared library. This standalone
 * configuration requires neither Python nor an installed PyVale package.
 */
#include "feebee.h"

#include <math.h>
#include <stdio.h>

int main(void)
{
    static const double coordinates[] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
    static const double normals[] = {0, 0, 1, 0, 0, 1, 0, 0, 1};
    static const double colors[] = {0.8, 0.25, 0.125};
    const FeebeeMesh mesh = {
        .element_count = 1,
        .nodes_per_element = FEEBEE_TRI3,
        .surface_type = FEEBEE_SOLID_COLOR,
        .material = FEEBEE_UNLIT,
        .object_type = FEEBEE_SOLID,
        .coordinates = {coordinates, 9},
        .normals = {normals, 9},
        .colors = {colors, 3}
    };
    const FeebeeCamera camera = {
        .center = {0, 0, 2},
        .pixel_00_center = {-1.5, 1.5, 0},
        .pixel_spacing = {0.375, 0, 0, 0, -0.375, 0}
    };
    const FeebeeScene scene = {
        .meshes = &mesh, .mesh_count = 1, .cameras = &camera, .camera_count = 1,
        .frame_count = 1, .refractive_index = 1
    };
    const FeebeeConfig config = {
        .image_height = 9, .image_width = 9, .samples = 1, .min_samples = 1,
        .max_depth = 1, .thread_count = 1, .background_color = {0.1, 0.2, 0.3},
        .print_level = 0
    };
    double pixels[9 * 9 * 3];
    FeebeeOutput output = {.pixels = pixels, .pixel_count = 3};
    if (feebee_render(&scene, &config, &output) != FEEBEE_INVALID_ARGUMENT ||
        feebee_last_error()[0] == '\0') {
        fprintf(stderr, "Feebee failed to reject an undersized image buffer.\n");
        return 1;
    }

    output.pixel_count = sizeof pixels / sizeof pixels[0];
    if (feebee_render(&scene, &config, &output) != FEEBEE_OK) {
        fprintf(stderr, "Feebee render failed: %s\n", feebee_last_error());
        return 1;
    }

    const size_t center = (4 * 9 + 4) * 3;
    for (size_t i = 0; i < 3; ++i) {
        if (!(fabs(pixels[center + i] - colors[i]) < 1e-12) ||
            !(fabs(pixels[i] - config.background_color[i]) < 1e-12)) {
            fprintf(stderr, "Unexpected Feebee pixel values.\n");
            return 1;
        }
    }
    return 0;
}
