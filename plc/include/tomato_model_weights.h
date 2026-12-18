#ifndef TOMATO_MODEL_WEIGHTS_H
#define TOMATO_MODEL_WEIGHTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TG_NUM_ALL_FEATURES 33u
#define TG_NUM_MODEL_FEATURES 18u
#define TG_STANDARD_NUM_CLASSES 5u
#define TG_CHERRY_NUM_CLASSES 3u

/**
 * @brief 8-byte cache-aligned preorder tree node stored in Flash/ROM.
 *
 * When feature_index >= 0, this is an internal split node:
 *   left child is stored immediately at (node_idx + 1),
 *   right child is stored at right_or_leaf.
 * When feature_index < 0, this is a leaf node:
 *   right_or_leaf indexes into the flattened leaf_probs table.
 */
typedef struct {
    float threshold;
    int16_t feature_index;
    uint16_t right_or_leaf;
} tg_tree_node_t;

typedef struct {
    uint16_t n_trees;
    uint16_t n_classes;
    uint16_t n_features;
    uint32_t total_nodes;
    uint32_t total_leaves;
    const tg_tree_node_t* nodes;
    const uint16_t* tree_roots;
    const float* leaf_probs;
    const int32_t* class_ids;
} tg_forest_model_t;

extern const uint16_t TG_MODEL_FEATURE_INDICES[TG_NUM_MODEL_FEATURES];
extern const tg_forest_model_t TG_MODEL_STANDARD;
extern const tg_forest_model_t TG_MODEL_CHERRY;

#ifdef __cplusplus
}
#endif

#endif /* TOMATO_MODEL_WEIGHTS_H */
