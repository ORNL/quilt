#ifndef Upwind2_H
#define Upwind2_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// 2nd order upwind +/- operators

template<int NX, int NY, int NZ>
class Upwind2M {
  public:
    static const int NH=2;
    static constexpr double ap=3./2.;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    static constexpr double a22 =   1. / 2. ;
    static constexpr double a21 = - 4. / 2. ;
    static constexpr double a20 =   3. / 2. ;

    static constexpr double a11 = - 1. / 1. ;
    static constexpr double a10 =   1. / 1. ;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>3, "Second order upwind requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) =      (   a22* f(i-2,j  ,k  )
                       + a21* f(i-1,j  ,k  )
                       + a20* f(i  ,j  ,k  ) ) *scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>3, "Second order upwind requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) =      (   a22* f(i  ,j-2,k  )
                       + a21* f(i  ,j-1,k  )
                       + a20* f(i  ,j  ,k  ) ) *scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>3, "Second order upwind requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) =      (   a22* f(i  ,j  ,k-2)
                       + a21* f(i  ,j  ,k-1)
                       + a20* f(i  ,j  ,k  ) ) *scale ;
      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if (i==NH+1) df(l) = (   a11* f(i-1,j  ,k  )
                               + a10* f(i  ,j  ,k  ) ) *scale ;
        if (i==NH+0) df(l) = 0.0 ;
      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
      }                  
    };                   

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if (j==NH+1) df(l) = (   a11* f(i  ,j-1,k  )
                               + a10* f(i  ,j  ,k  ) ) *scale ;
        if (j==NH+0) df(l) = 0.0 ;
      }
    };

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if (k==NH+1) df(l) = (   a11* f(i  ,j  ,k-1)
                               + a10* f(i  ,j  ,k  ) ) *scale ;
        if (k==NH+0) df(l) = 0.0 ;
      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
      }
    };
};

template<int NX, int NY, int NZ>
class Upwind2P {
  public:
    static const int NH=2;
    static constexpr double ap=-3./2.;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;

    static constexpr double a22 =   1. / 2. ;
    static constexpr double a21 = - 4. / 2. ;
    static constexpr double a20 =   3. / 2. ;

    static constexpr double a11 = - 1. / 1. ;
    static constexpr double a10 =   1. / 1. ;

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>3, "Second order upwind requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        df(l) =      ( - a22* f(i+2,j  ,k  )
                       - a21* f(i+1,j  ,k  )
                       - a20* f(i  ,j  ,k  ) ) *scale ;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>3, "Second order upwind requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        df(l) =      ( - a22* f(i  ,j+2,k  )
                       - a21* f(i  ,j+1,k  )
                       - a20* f(i  ,j  ,k  ) ) *scale ;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>3, "Second order upwind requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        df(l) =      ( - a22* f(i  ,j  ,k+2)
                       - a21* f(i  ,j  ,k+1)
                       - a20* f(i  ,j  ,k  ) ) *scale ;
      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        if (i==NH+NX-1-1) df(l) = ( - a11* f(i+1,j  ,k  )
                                    - a10* f(i  ,j  ,k  ) ) *scale ;
        if (i==NH+NX-1-0) df(l) = 0.0 ;
      }                  
    };                   

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
      }
    };

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        if (j==NH+NY-1-1) df(l) = ( - a11* f(i  ,j+1,k  )
                                    - a10* f(i  ,j  ,k  ) ) *scale ;
        if (j==NH+NY-1-0) df(l) = 0.0 ;
      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        if (k==NH+NZ-1-1) df(l) = ( - a11* f(i  ,j  ,k+1)
                                    - a10* f(i  ,j  ,k  ) ) *scale ;
        if (k==NH+NZ-1-0) df(l) = 0.0 ;
      }
    };
};
#endif
