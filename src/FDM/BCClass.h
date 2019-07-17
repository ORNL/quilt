#ifndef BC_H
#define BC_H

#include "FDM/Tulle.h"

template<int NX, int NY, int NZ>
class BC {
    private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

    public :
    virtual void x_lft(StridedFieldVarType f) { } ;
    virtual void x_rgt(StridedFieldVarType f) { } ;
    virtual void y_lft(StridedFieldVarType f) { } ;
    virtual void y_rgt(StridedFieldVarType f) { } ;
    virtual void z_lft(StridedFieldVarType f) { } ;
    virtual void z_rgt(StridedFieldVarType f) { } ;
};
#endif
