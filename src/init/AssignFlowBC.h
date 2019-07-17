#ifndef ASSIGNFLOWBC_H
#define ASSIGNFLOWBC_H

#include "FDM/FlowBCClass.h"

#include "init/uniform_flow.h"
#include "init/constant_pressure.h"
#include "init/free_slip_wall.h"
#include "init/no_slip_wall.h"

template<int NX, int NY, int NZ>
class AssignFlowBC {
  private:
    typedef FlowBC<NX,NY,NZ> BC_T;
  public:
    static void assign_bc_type(BC_T* &bc_ptr, std::string bc_type) {
      if(bc_type=="uniform_flow")
        bc_ptr = new uniform_flow<NX,NY,NZ>();
      else if(bc_type=="constant_pressure")
        bc_ptr = new constant_pressure<NX,NY,NZ>();
       else if(bc_type=="free_slip_wall")
         bc_ptr = new free_slip_wall<NX,NY,NZ>();
       else if(bc_type=="no_slip_wall")
         bc_ptr = new no_slip_wall<NX,NY,NZ>();
      else {
        printf("Invalid BC %s\n", bc_type.c_str());
        exit(EXIT_FAILURE);
      }
    }
};
#endif
