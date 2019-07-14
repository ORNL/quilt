#ifndef ONECYLINDER_H
#define ONECYLINDER_H

#include "FDM/Yarn.h"

void initOneCylinder(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F);
void initOneCylinder(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double rc);
void initOneCylinder(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double lc[3], double rc);

#endif
