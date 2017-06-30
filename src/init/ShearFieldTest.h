#ifndef SHEARFIELDTEST_H
#define SHEARFIELDTEST_H

#include "FDM/Yarn.h"

// Shear Field Test
    void ShearFieldTest(const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F);

// Shear Field Test
    void ShearFieldTestVelocity(const int NX, const int NY, const int NZ, Yarn::VectorFieldType Vel, double simtime);

#endif

