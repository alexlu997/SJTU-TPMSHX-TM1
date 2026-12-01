#ifndef TPMSHX_GRID_C_API_H
#define TPMSHX_GRID_C_API_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* The preparation and solver C interfaces use this port record. All values use float64. */
typedef struct {
    int32_t direction;
    uint32_t active;
    double values[2][4];
    uint32_t present[2][4]; /* center, width, second center, second width. */
} tpmshx_grid_port_v1;
#ifdef __cplusplus
}
#endif
#endif
