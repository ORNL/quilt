#ifndef PISOLITE_H
#define PISOLITE_H 

#include <cfloat>
#include <Kokkos_Core.hpp>
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/Staggered.h"
#include "RunParams.h"
#include "GlobalVariables.h"

template<int NX, int NY, int NZ>
class Pisolite {
  private: 
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
    typedef typename Yarn::ScalarFieldType             ScalarFieldType;
    typedef typename Yarn::VectorFieldType             VectorFieldType;
    typedef typename Yarn::TensorFieldType             TensorFieldType;
    typedef typename Yarn::StridedScalarFieldType      StridedScalarFieldType;
    static const size_type NP= NX   * NY   * NZ   ;
    static const size_type NG=(NX+1)*(NY+1)*(NZ+1);
    typedef typename Kokkos::View<double**> StaggeredVectorType ;

  public:
    static void add_porosity_term( ScalarFieldType F,
                                   StaggeredVectorType Vel,
                                   VectorFieldType R) {
      const double k_sm = param.getfloat("small_permeability");
      const double mu   = param.getfloat("mu_P");

      const double scale[3] = {1., 1., 1.};
      VectorFieldType FM ("FM", NP, 3);
      Staggered<NX,NY,NZ>::P2F(F,FM);

      double dd = param.getfloat("delx");
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        for (int p=0; p<3; p++) R(n,p)-= Vel(n,p)*mu*(1.0-He(FM(n,p), dd))/k_sm;
      } );
    }
};

#endif

