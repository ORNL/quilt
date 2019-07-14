#ifndef SPHERE_H
#define SPHERE_H

#include "FDM/Yarn.h"

void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F);
void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double rc);
void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double rc, int nsp_per_dir);
void initSphere(const size_t NP, const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F, double loc[3], double rc);

#endif
