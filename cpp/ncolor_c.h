/*
 * ncolor_c.h: the C interface to ncolor.
 *
 * Every tool in the package, callable from C and from any language with a C
 * foreign-function interface. The WebAssembly build is this same interface.
 *
 *     ncolor_engine* e = ncolor_engine_new(0);
 *     int64_t shape[2] = {height, width};
 *     int used = ncolor_label(e, labels, NCOLOR_I32, 2, shape, NULL, colors);
 *     if (used < 0) puts(ncolor_last_error());
 *     ncolor_engine_free(e);
 *
 * Images are C-contiguous, last axis fastest. A function that can fail returns
 * a negative ncolor_status, and ncolor_last_error() then has the message.
 *
 * An engine keeps its thread pool and buffers between calls. Use one from one
 * thread at a time; separate engines are independent.
 */

#ifndef NCOLOR_C_H
#define NCOLOR_C_H

#include <stdint.h>

#if defined(NCOLOR_SHARED) && defined(_WIN32)
  #ifdef NCOLOR_BUILD
    #define NCOLOR_API __declspec(dllexport)
  #else
    #define NCOLOR_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__)
  #define NCOLOR_API __attribute__((visibility("default"), used))
#else
  #define NCOLOR_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ncolor_engine ncolor_engine;
typedef struct ncolor_options ncolor_options;
typedef struct ncolor_prepared ncolor_prepared;

/* Element types. Boolean images are NCOLOR_U8. */
enum ncolor_dtype {
    NCOLOR_U8, NCOLOR_U16, NCOLOR_U32, NCOLOR_U64,
    NCOLOR_I8, NCOLOR_I16, NCOLOR_I32, NCOLOR_I64,
    NCOLOR_F32, NCOLOR_F64
};

enum ncolor_status {
    NCOLOR_INVALID = -1,    /* bad argument or option */
    NCOLOR_OVERFLOW = -2,   /* a value does not fit */
    NCOLOR_NO_MEMORY = -3,
    NCOLOR_FAILED = -4
};

/* Message for the latest failure on this thread. */
NCOLOR_API const char* ncolor_last_error(void);

/* n_threads <= 0 uses every core. Returns NULL on failure. */
NCOLOR_API ncolor_engine* ncolor_engine_new(int n_threads);
NCOLOR_API void ncolor_engine_free(ncolor_engine* e);
NCOLOR_API int ncolor_engine_threads(const ncolor_engine* e);
/* Give the buffers back; the next call allocates them again. */
NCOLOR_API int ncolor_engine_release(ncolor_engine* e);

/*
 * Options are set by name, with the names and defaults of the Python keywords:
 * for example "n", "conn", "expand_mode", or "soft_extra_edges". Anything not
 * set keeps its default, and a NULL options pointer means all defaults. A
 * function rejects a name it does not know.
 *
 * Numbers also set booleans (0 or 1). Arrays are copied and may have any
 * element type that holds the values. Edge lists are integer pairs, so
 * ``count`` is twice the number of edges.
 */
NCOLOR_API ncolor_options* ncolor_options_new(void);
NCOLOR_API void ncolor_options_free(ncolor_options* o);
NCOLOR_API int ncolor_set_number(ncolor_options* o, const char* name, double value);
NCOLOR_API int ncolor_set_text(ncolor_options* o, const char* name, const char* value);
NCOLOR_API int ncolor_set_array(ncolor_options* o, const char* name,
                                const void* data, int dtype, int64_t count);

/*
 * What the engine's latest call produced besides its direct output.
 *
 * ncolor_number returns one value, or NaN when the name does not apply:
 *   "n_conflicts"        neighbors sharing a color; nonzero means no valid
 *                        coloring was found in the search budget
 *   "n_soft_violations"  soft pairs sharing a color
 *   "n_labels"           labels in the output of ncolor_format_labels
 *   "n_removed"          components it dropped, or pixels removed as spurs
 *   "had_disjoint"       1 if it found a label in more than one piece
 *   "is_mask"            1 if ncolor_delete_spurs used the rule for masks
 *
 * ncolor_result returns an array, or NULL on failure. It stays valid until the
 * engine's next call. The names are listed with each function below.
 */
NCOLOR_API double ncolor_number(const ncolor_engine* e, const char* name);
NCOLOR_API const void* ncolor_result(ncolor_engine* e, const char* name, int* dtype, int64_t* count);

/*
 * Color a label image. ``out`` takes one byte per pixel, or NULL to compute
 * only the tables. Returns the number of colors used. Results:
 *   "lut"              color of each cell by compact number 1..N; entry 0 is 0.
 *                      Further pieces of a label are cells of their own, numbered
 *                      after the labels, as in ncolor_split_labels. Labels stay
 *                      whole if "split" is 0, ``out`` is NULL, or the call has
 *                      edges, "track_labels", or "previous"
 *   "labels"           the image's own label for each of those numbers *
 *   "colors_by_label"  color by the image's own label *
 *   "soft_pairs"       soft contacts found, as pairs of compact numbers
 * Those marked * need the option "track_labels" or "previous". "previous" is
 * an earlier "colors_by_label": cells keep those colors where possible.
 */
NCOLOR_API int ncolor_label(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                            const ncolor_options* o, uint8_t* out);

/*
 * Do the image work once, then color as often as needed. Returns NULL on failure.
 * Separate pieces of a label count as cells, also in "lut", unless "split" is 0.
 */
NCOLOR_API ncolor_prepared* ncolor_prepare(ncolor_engine* e, const void* labels, int dtype, int ndim,
                                           const int64_t* shape, const ncolor_options* o);
NCOLOR_API void ncolor_prepared_free(ncolor_prepared* p);
NCOLOR_API int ncolor_prepared_labels(const ncolor_prepared* p);
/* Options "n", "max_depth", and "de_table". Result "lut". ``out`` may be NULL. */
NCOLOR_API int ncolor_color_prepared(ncolor_engine* e, const ncolor_prepared* p, const ncolor_options* o, uint8_t* out);

/* Neighboring labels. Returns the number of pairs. Result "pairs". */
NCOLOR_API int ncolor_connect(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                              const ncolor_options* o);

/*
 * Color a graph given 0-indexed vertex pairs. ``out`` takes one byte per
 * vertex. Options also include "soft_edges" and "previous", the latter one
 * color per vertex. Returns the number of colors used.
 */
NCOLOR_API int ncolor_color_graph(ncolor_engine* e, const int32_t* edges, int n_edges, int n_vertices,
                                  const ncolor_options* o, uint8_t* out);
/* The smallest vertex count that covers every edge. */
NCOLOR_API int ncolor_vertex_count(const int32_t* edges, int n_edges);

/*
 * The last stages of ncolor_label, for a host that finds the contacts itself,
 * such as a GPU. ``labels`` lists every label present in ascending order;
 * ``hard`` and ``soft`` are pairs of those labels. Same results as
 * ncolor_label.
 */
NCOLOR_API int ncolor_color_contacts(ncolor_engine* e, const int32_t* labels, int n_labels,
                                     const int32_t* hard, int n_hard, const int32_t* soft, int n_soft,
                                     const ncolor_options* o);

/*
 * Renumber labels to 1..N with background 0. Returns the largest value in
 * ``out``. Options: "background", "ignore", "clean", "min_area", "despur",
 * "first_seen".
 */
NCOLOR_API int ncolor_format_labels(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                                    const ncolor_options* o, int32_t* out);

/*
 * Grow labels over the background. Options: "p", "wrap", "mode", and one of
 * "axes" and "exclude_axes". Those take one axis number or an array of them,
 * negative ones counting from the last axis, and name the axes to grow along
 * or to leave out. Each slice along the axes left out is expanded on its own,
 * and one without labels stays 0. For ncolor_label and ncolor_prepare they are
 * "expand_axes" and "expand_exclude_axes", and limit only the growth: cells
 * that meet along any axis are still neighbors.
 */
NCOLOR_API int ncolor_expand_labels(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                                    const ncolor_options* o, int32_t* out);
/* The same, with each pixel's distance to its label. No option "mode". */
NCOLOR_API int ncolor_expand_with_distance(ncolor_engine* e, const void* labels, int dtype, int ndim,
                                           const int64_t* shape, const ncolor_options* o, int32_t* out, double* distance);

/*
 * Connected components, numbered in scan order. Returns how many. Options:
 * "conn", and "per_label" to join only pixels of equal value, which adds the
 * result "source_labels".
 */
NCOLOR_API int ncolor_connected_components(ncolor_engine* e, const void* image, int dtype, int ndim,
                                           const int64_t* shape, const ncolor_options* o, int32_t* out);

/*
 * Give each separate piece of a label a number, as ncolor_label does before it
 * colors. Returns how many. Option "wrap". Result: "source_labels", the label
 * each piece came from, with entry 0 for background.
 */
NCOLOR_API int ncolor_split_labels(ncolor_engine* e, const void* labels, int dtype, int ndim,
                                   const int64_t* shape, const ncolor_options* o, int32_t* out);

/*
 * Measure labels 1..N. Returns N. Option "n_labels". Results: "area",
 * "bbox_min", "bbox_max" (exclusive), and "centroid", the last three with one
 * row per label and one column per axis.
 */
NCOLOR_API int ncolor_regionprops(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                                  const ncolor_options* o);

/*
 * Remove spurs from a mask or a label image; "kind" forces one or the other.
 * Options: "kind", "mode", "hole_threshold", "threshold", "max_iter",
 * "max_iters", "remove_thin". Returns 0.
 */
NCOLOR_API int ncolor_delete_spurs(ncolor_engine* e, const void* image, int dtype, int ndim, const int64_t* shape,
                                   const ncolor_options* o, int32_t* out);

/*
 * Distances between labels. Options "p" and "wrap".
 * class_distance: ``class_of[u]`` puts label u in class 1..n_classes, or 0 to
 *   leave it out. ``out`` is n_classes images of distance to that class.
 * label_distances: ``out`` is an n_labels by n_labels table.
 */
NCOLOR_API int ncolor_class_distance(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                                     const int32_t* class_of, int n_class_of, int n_classes,
                                     const ncolor_options* o, double* out);
NCOLOR_API int ncolor_label_distances(ncolor_engine* e, const void* labels, int dtype, int ndim, const int64_t* shape,
                                      int n_labels, const ncolor_options* o, double* out);

/*
 * Graph helpers on compressed sparse row arrays, which list both directions
 * of every edge. The first two leave "indptr" and "indices" (and "weights")
 * as results. ncolor_anneal improves a coloring in place against same-colored
 * two-hop neighbors and a weighted penalty graph; its result "loss" is a
 * number. Options: "n_colors", "alpha_2hop", "gamma_iou", "n_iters",
 * "patience", "T0", "T_min", "alpha_cool", "rng_seed".
 */
NCOLOR_API int ncolor_two_hop(ncolor_engine* e, const int32_t* indptr, int n_indptr, const int32_t* indices, int n_indices);
NCOLOR_API int ncolor_symmetric_graph(ncolor_engine* e, const int32_t* u, const int32_t* v, const double* w,
                                      int n_pairs, int n_vertices);
NCOLOR_API int ncolor_anneal(ncolor_engine* e, int n_vertices,
                             const int32_t* indptr, const int32_t* indices,
                             const int32_t* two_hop_indptr, const int32_t* two_hop_indices,
                             const int32_t* weighted_indptr, const int32_t* weighted_indices, const double* weights,
                             const ncolor_options* o, uint8_t* colors);

#ifdef __cplusplus
}
#endif

#endif /* NCOLOR_C_H */
