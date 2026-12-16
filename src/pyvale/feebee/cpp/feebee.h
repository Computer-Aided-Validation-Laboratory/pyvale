// ================================================================================
// pyvale: the python validation engine
// License: MIT
// Copyright (C) 2025 The Computer Aided Validation Team
// ================================================================================

/* PyVale Feebee C ABI, MIT license. */
#ifndef PYVALE_FEEBEE_H
#define PYVALE_FEEBEE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(FEEBEE_BUILD_LIBRARY)
#    define FEEBEE_API __declspec(dllexport)
#  else
#    define FEEBEE_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define FEEBEE_API __attribute__((visibility("default")))
#else
#  define FEEBEE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    FEEBEE_OK = 0,
    FEEBEE_INVALID_ARGUMENT = 1,
    FEEBEE_INTERRUPTED = 2,
    FEEBEE_RENDER_ERROR = 3
};
enum {
    FEEBEE_TRI3 = 3, FEEBEE_QUAD4 = 4, FEEBEE_TRI6 = 6,
    FEEBEE_QUAD8 = 8, FEEBEE_QUAD9 = 9
};
enum { FEEBEE_SOLID_COLOR = 0, FEEBEE_TEXTURE = 1 };
enum {
    FEEBEE_DIFFUSE = 1, FEEBEE_SPECULAR = 2, FEEBEE_REFRACTIVE = 3,
    FEEBEE_UNLIT = 4
};
enum { FEEBEE_SOLID = 0, FEEBEE_SHELL = 1 };
enum { FEEBEE_FLAT = 0, FEEBEE_BLENDED = 1, FEEBEE_ANGLE_AVERAGED = 2 };
enum {
    FEEBEE_NEAREST = 0, FEEBEE_LANCZOS_2 = 1, FEEBEE_LANCZOS_3 = 2,
    FEEBEE_CATMULL_ROM = 3, FEEBEE_MITCHELL_NETRAVALI = 4,
    FEEBEE_BSPLINE = 5, FEEBEE_QUINTIC_SPLINE = 6
};
enum {
    FEEBEE_PPM = 0, FEEBEE_TIFF_8 = 1, FEEBEE_TIFF_16 = 2,
    FEEBEE_BMP_8 = 3, FEEBEE_BMP_24 = 4
};
enum { FEEBEE_MONO = 1, FEEBEE_RGB = 3 };

/* All array counts are in doubles. Arrays are contiguous, last axis fastest. */
typedef struct FeebeeArray {
    const double *data;
    size_t count;
} FeebeeArray;

typedef struct FeebeeMesh {
    size_t element_count;
    int32_t nodes_per_element;
    int32_t surface_type;
    int32_t material;
    int32_t object_type;
    int32_t priority;
    double refractive_index;
    double thickness;
    FeebeeArray coordinates; /* [frames, elements, nodes_per_element, 3] */
    FeebeeArray normals;     /* Same shape as coordinates. */
    FeebeeArray colors;      /* Solid color only: [frames, elements, 3]. */
    FeebeeArray uvs;         /* Texture only: [elements, nodes_per_element, 2]. */
    FeebeeArray texture;     /* Texture only: [texture_height, texture_width]. */
    int32_t texture_height;
    int32_t texture_width;
} FeebeeMesh;

typedef struct FeebeeCamera {
    double center[3];
    double pixel_00_center[3];
    double pixel_spacing[6]; /* Two XYZ vectors, horizontal then vertical. */
    double defocus_disc[6];  /* Same layout. Zero for a pinhole camera. */
} FeebeeCamera;

typedef struct FeebeeScene {
    const FeebeeMesh *meshes;
    size_t mesh_count;
    const FeebeeCamera *cameras;
    size_t camera_count;
    int32_t frame_count;
    double refractive_index;
} FeebeeScene;

typedef struct FeebeeConfig {
    int32_t image_height;
    int32_t image_width;
    int32_t samples;       /* Maximum samples per pixel. */
    int32_t min_samples;   /* Minimum samples before adaptive early exit. */
    int32_t shading;
    int32_t texture_sampler;
    int32_t max_depth;
    int32_t min_refractive_depth;
    int32_t thread_count;  /* Zero uses the OpenMP default. */
    int32_t handle_sigint; /* Set to 1 to handle Ctrl+C during rendering. */
    double adaptive_error_threshold; /* Luminance std-error threshold; <= 0 disables. */
    double background_color[3];
    int32_t print_level; /* 0 disables informational output; > 0 prints progress. */
} FeebeeConfig;

typedef struct FeebeeOutput {
    /* Optional [frames, cameras, height, width, grayscale ? 1 : 3] buffer. */
    double *pixels;
    size_t pixel_count; /* Capacity in doubles. */
    /* Optional UTF-8 path to an existing directory for image files. */
    const char *directory;
    int32_t grayscale;
    int32_t format;        /* File output only. */
    int32_t bit_depth;     /* File output only: 8, 10, 12, or 16. */
    int32_t channel_count; /* File output only: FEEBEE_MONO or FEEBEE_RGB. */
} FeebeeOutput;

/* Synchronous. All buffers are borrowed for the call. Supply pixels, a
 * directory, or both. Calls are serialized. On failure, output may be partial. */
FEEBEE_API int32_t feebee_render(const FeebeeScene *scene,
                                const FeebeeConfig *config,
                                const FeebeeOutput *output);

/* Diagnostic from the last render on this thread, valid until the next render.
 * Empty after success. The caller must not free the string. */
FEEBEE_API const char *feebee_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
