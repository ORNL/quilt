#ifndef STAMMEL_H
#define STAMMEL_H

#include <assert.h>
#include "FDM/Yarn.h"
#include "FDM/Inego.h"
#include "GlobalVariables.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template <int NX, int NY, int NZ>
class Stammel {
  private:
    static const size_t NP=NX*NY*NZ;
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<bool *>  BoolYNFieldType;

  public:
    /* ---------------------------------------------------------------------- */
    static double sum_xyz(ScalarFieldType F, BoolYNFieldType cn, ScalarFieldType wt) {
      double sum;
      Kokkos::parallel_reduce(NX*NY*NZ, KOKKOS_LAMBDA(const size_t &n, double &lsum) {
        if(cn(n)) lsum+=F(n)*wt(n);
      }, sum);
      sum=boost::mpi::all_reduce(globalcomm, sum, std::plus<double>());
      return sum;
    }

    /* ---------------------------------------------------------------------- */
    static std::vector<double> sum_yz(ScalarFieldType F) {
      BoolYNFieldType cn("cn", NP);
      ScalarFieldType wt("wt", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t &n) {
        cn(n) = true;
        wt(n) = 1.0;
      } );
      return sum_yz(F, cn, wt);
    }

    /* ---------------------------------------------------------------------- */
    static std::vector<double> sum_yz(ScalarFieldType F, BoolYNFieldType cn, ScalarFieldType wt) {
      std::vector<double> sum(NX);
      for(int i=0; i<NX; i++) {
        Kokkos::parallel_reduce(NY*NZ, KOKKOS_LAMBDA(const size_t &n, double &lsum) {
          int d, j, k;
          TUP::tie(d,j,k)=Inego< 1,NY,NZ>(n);
          size_t ng      =Inego<NX,NY,NZ>(i,j,k);
          if(cn(ng)) lsum+=F(ng)*wt(ng);
        }, sum[i]);
      }
      boost::mpi::all_reduce(cartcomm.yz, boost::mpi::inplace_t<double*>(sum.data()), NX, std::plus<double>());
      return sum;
    }
};

#endif
