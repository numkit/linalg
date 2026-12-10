// Sparse graph, ordering, Dulmage-Mendelsohn, symbolic Cholesky, and ILU wrappers.

#include <numkit/linalg.hpp>
#include <numkit/value/sparse_ops.hpp>

namespace numkit::linalg {

Value amd(const Value &a, const Value &opts, keel::Allocator *mr)
{
    return numkit::sparseAmd(a, opts, mr);
}

void symamd(const Value &a, const Value &knobs, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    numkit::sparseSymamd(a, knobs, outs, mr);
}

void colamd(const Value &a, const Value &knobs, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    numkit::sparseColamd(a, knobs, outs, mr);
}

Value sprank(const Value &a, keel::Allocator *mr)
{
    return numkit::sparseSprank(a, mr);
}

void dmperm(const Value &a, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    numkit::sparseDmperm(a, outs, mr);
}

void etree(const Value &a, const Value &mode, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    numkit::sparseEtree(a, mode, outs, mr);
}

void symbfact(const Value &a, const Value &kind, const Value &mode,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    numkit::sparseSymbfact(a, kind, mode, outs, mr);
}

void ilu(const Value &a, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    numkit::sparseIlu(a, opts, outs, mr);
}

} // namespace numkit::linalg
