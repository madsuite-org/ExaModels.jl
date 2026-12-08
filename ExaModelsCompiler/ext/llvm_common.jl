# LLVM helpers shared by the device extensions that check kernels at the IR level
# (ExaModelsCompilerAMDGPUExt, ExaModelsCompilerOneAPIExt).  The including module defines
# `API = LLVM.API`.

# The kernel-argument size of each parameter of `f`: a `byref` or `byval` parameter's
# pointee, else the parameter's own type, as the data layout lays them out.
function _param_sizes(mod::LLVM.Module, f::LLVM.Function)
    dl = API.LLVMGetModuleDataLayout(mod)
    kinds = [API.LLVMGetEnumAttributeKindForName(a, length(a)) for a in ("byref", "byval")]
    return map(enumerate(LLVM.parameters(f))) do (i, p)
        T = Base.unsafe_convert(API.LLVMTypeRef, LLVM.value_type(p))
        for k in kinds
            a = API.LLVMGetEnumAttributeAtIndex(f, UInt32(i), k)
            a == C_NULL || (T = API.LLVMGetTypeAttributeValue(a); break)
        end
        Int(API.LLVMABISizeOfType(dl, T))
    end
end
