#ifndef CENTDERV2_H
#define CENTDERV2_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// ----------------------------------------------------------------------
//  2nd order centered finite difference method
//  1st order at the boundaries
// ----------------------------------------------------------------------

template<int NX, int NY, int NZ>
class CentDerv2 {
  public:
    static const int NH=1;

  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;

    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    static constexpr double ae =  1./  2.;

  public: 
    //---------------------------------------
    struct dfdx{
      static_assert(NX==1 || NX>3, "CentDerv2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) = ( ae *( f(i+1,j,k)-f(i-1,j,k) ) )*scale;
      }
    };

    //---------------------------------------
    struct dfdy{
      static_assert(NY==1 || NY>3, "CentDerv2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) = ( ae *( f(i,j+1,k)-f(i,j-1,k) ) )*scale;
      }
    };

    //---------------------------------------
    struct dfdz{
      static_assert(NZ==1 || NZ>3, "CentDerv2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) = ( ae *( f(i,j,k+1)-f(i,j,k-1) ) )*scale;
      }
    };

    //---------------------------------------
    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if(i==NH+0) df(l) = (-1.*f(i,j,k) +1.*f(i+1,j,k))*scale;
      }
    };

    //---------------------------------------
    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if(i==NH+NX-1-0) df(l) =-(-1.*f(i,j,k) +1.*f(i-1,j,k))*scale;
      }
    };

    //---------------------------------------
    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if(j==NH+0) df(l) = (-1.*f(i,j,k) +1.*f(i,j+1,k))*scale;
      }
    };
    //---------------------------------------
    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if(j==NH+NY-1-0) df(l) =-(-1.*f(i,j,k) +1.*f(i,j-1,k))*scale;
      }
    };

    //---------------------------------------
    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if(k==NH+0) df(l) = (-1.*f(i,j,k) +1.*f(i,j,k+1))*scale;
      }
    };
    //---------------------------------------
    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if(k==NH+NZ-1-0) df(l) =-(-1.*f(i,j,k) +1.*f(i,j,k-1))*scale;
      }
    };
};

#endif
