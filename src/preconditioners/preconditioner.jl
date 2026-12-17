import LinearAlgebra: ldiv!
import Base: \, size

@doc raw"""
    AbstractPreconditioner

Abstract type for preconditioners.
Should implement the following methods:
- ldiv!(y, P::AbstractPreconditioner, x::AbstractVector)
- ldiv!(P::AbstractPreconditioner, x::AbstractVector)
- \\(P::AbstractPreconditioner, x::AbstractVector)
- size(P::AbstractPreconditioner)
"""
abstract type AbstractPreconditioner{T} end;

# Without this, a preconditioner that doesn't implement `\` falls into Base's generic
# `\(x, y) = adjoint(adjoint(y) / adjoint(x))` and fails on `adjoint` instead of naming `\`.
\(P::AbstractPreconditioner, x::AbstractVector) =
    throw(MethodError(\, (P, x)))

Base.size(P::AbstractPreconditioner, i) = size(P)[i]
