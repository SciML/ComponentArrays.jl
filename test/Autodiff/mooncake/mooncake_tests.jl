# Included only on Julia < 1.14 (see autodiff_tests.jl): no released Mooncake loads on
# Julia 1.14 because `Core.Compiler.WorldView` was removed in 1.14.
import Mooncake

@testset "Mooncake" begin
    # Native Mooncake rules — gradient through `getproperty` on a flat ComponentVector
    # and on a ComponentVector with nested axes.
    flat = ComponentArray(a = 1.0, b = 2.0, c = 3.0)
    loss_flat(p) = sum(abs2, p.a) + 0.5 * p.b + p.c^2
    let
        cache = Mooncake.prepare_gradient_cache(loss_flat, flat)
        _, g = Mooncake.value_and_gradient!!(cache, loss_flat, flat)
        @test getdata(g[2]) ≈ [2.0, 0.5, 6.0]
    end

    u0 = ComponentArray(x = 1.0, y = 2.0)
    p_all = ComponentArray(a = 3.0, b = 4.0, c = 5.0)
    nested = ComponentArray(; u0, p_all)
    loss_nested(θ) = sum(abs2, θ.u0) + 0.5 * sum(abs2, θ.p_all)
    let
        cache = Mooncake.prepare_gradient_cache(loss_nested, nested)
        _, g = Mooncake.value_and_gradient!!(cache, loss_nested, nested)
        @test getdata(g[2]) ≈ [2.0, 4.0, 3.0, 4.0, 5.0]
    end

    # @from_rrule round-trip — this is the path that fails without the extension,
    # because ComponentArrays' `ChainRulesCore.rrule` for `getdata`/`getproperty`/
    # `Type{ComponentArray}(...)` returns `ComponentArray` cotangents that Mooncake's
    # `increment_and_get_rdata!` dispatch rejects by default. Downstream SciML
    # packages hit this whenever they declare an `@from_rrule` with a ComponentArray
    # argument, which is how the SciMLSensitivity tutorials exercised it.
    sum_abs2(x::AbstractArray) = sum(abs2, x)
    function ChainRulesCore.rrule(::typeof(sum_abs2), x::AbstractArray)
        y = sum_abs2(x)
        function sum_abs2_pb(Δy)
            return (
                ChainRulesCore.NoTangent(),
                ComponentArray(2 .* Δy .* getdata(x), getaxes(x)),
            )
        end
        return y, sum_abs2_pb
    end
    function ChainRulesCore.rrule(::typeof(sum_abs2), x::AbstractVector)
        y = sum_abs2(x)
        sum_abs2_pb(Δy) = (ChainRulesCore.NoTangent(), 2 .* Δy .* x)
        return y, sum_abs2_pb
    end
    Mooncake.@from_rrule(
        Mooncake.DefaultCtx,
        Tuple{typeof(sum_abs2), ComponentVector{Float64, Vector{Float64}}},
    )

    # (a) ComponentArray cotangent against a flat-Array-backed CV fdata
    let
        v = ComponentArray(a = 1.0, b = 2.0, c = 3.0)
        cache = Mooncake.prepare_gradient_cache(sum_abs2, v)
        val, g = Mooncake.value_and_gradient!!(cache, sum_abs2, v)
        @test val ≈ 14.0
        @test getdata(g[2]) ≈ [2.0, 4.0, 6.0]
    end

    # (b) Nested ComponentArray constructed with `ComponentArray(; u0, p_all)`
    #     — the "feedback_control.md" layout from SciMLSensitivity#1419.
    let
        nested2 = ComponentArray(; u0 = [1.0, 2.0], p_all = ComponentArray(a = 3.0, b = 4.0))
        cache = Mooncake.prepare_gradient_cache(sum_abs2, nested2)
        val, g = Mooncake.value_and_gradient!!(cache, sum_abs2, nested2)
        @test val ≈ 30.0
        @test getdata(g[2]) ≈ [2.0, 4.0, 6.0, 8.0]
    end

    # (c) Raw Array cotangent (not ComponentArray-wrapped) against a flat-Array-backed
    #     CV fdata — the shape a plain rrule returns when it's unaware of ComponentArrays.
    sum_abs2_rawgrad(x::AbstractArray) = sum(abs2, x)
    function ChainRulesCore.rrule(::typeof(sum_abs2_rawgrad), x::ComponentVector)
        y = sum_abs2_rawgrad(x)
        sum_abs2_rawgrad_pb(Δy) = (ChainRulesCore.NoTangent(), 2 .* Δy .* getdata(x))
        return y, sum_abs2_rawgrad_pb
    end
    Mooncake.@from_rrule(
        Mooncake.DefaultCtx,
        Tuple{typeof(sum_abs2_rawgrad), ComponentVector{Float64, Vector{Float64}}},
    )
    let
        v = ComponentArray(a = 1.0, b = 2.0, c = 3.0)
        cache = Mooncake.prepare_gradient_cache(sum_abs2_rawgrad, v)
        val, g = Mooncake.value_and_gradient!!(cache, sum_abs2_rawgrad, v)
        @test val ≈ 14.0
        @test getdata(g[2]) ≈ [2.0, 4.0, 6.0]
    end

    # (d) Same as (c), but for a genuine ComponentMatrix (N=2) fdata, not just a
    #     ComponentVector — `ComponentArray(a = <matrix>, ...)` actually produces a
    #     ComponentVector whose fields are matrix-shaped views, so a real ComponentMatrix
    #     needs `ComponentMatrix(data, Axis(...), Axis(...))`.
    sum_abs2_rawgrad_mat(x::AbstractArray) = sum(abs2, x)
    function ChainRulesCore.rrule(::typeof(sum_abs2_rawgrad_mat), x::ComponentMatrix)
        y = sum_abs2_rawgrad_mat(x)
        pb(Δy) = (ChainRulesCore.NoTangent(), 2 .* Δy .* getdata(x))
        return y, pb
    end
    Mooncake.@from_rrule(
        Mooncake.DefaultCtx,
        Tuple{typeof(sum_abs2_rawgrad_mat), ComponentMatrix{Float64, Matrix{Float64}}},
    )
    let
        cm = ComponentMatrix(Matrix(reshape(1.0:6.0, 2, 3)), Axis(r = 1:2), Axis(c = 1:3))
        cache = Mooncake.prepare_gradient_cache(sum_abs2_rawgrad_mat, cm)
        val, g = Mooncake.value_and_gradient!!(cache, sum_abs2_rawgrad_mat, cm)
        @test val ≈ sum(abs2, getdata(cm))
        @test getdata(g[2]) ≈ 2 .* getdata(cm)
    end

    # (e) A cotangent whose dimensionality doesn't match fdata's (e.g. a Vector cotangent
    #     for a ComponentMatrix fdata) must fail loudly rather than silently broadcast
    #     against the wrong shape (a length-matching Vector can broadcast validly-but-
    #     wrongly against a same-length-first-dimension Matrix).
    sum_abs2_badshape(x::AbstractArray) = sum(abs2, x)
    function ChainRulesCore.rrule(::typeof(sum_abs2_badshape), x::ComponentMatrix)
        y = sum_abs2_badshape(x)
        pb(Δy) = (ChainRulesCore.NoTangent(), ones(size(getdata(x), 1)))  # wrong shape
        return y, pb
    end
    Mooncake.@from_rrule(
        Mooncake.DefaultCtx,
        Tuple{typeof(sum_abs2_badshape), ComponentMatrix{Float64, Matrix{Float64}}},
    )
    let
        cm = ComponentMatrix(Matrix(reshape(1.0:6.0, 2, 3)), Axis(r = 1:2), Axis(c = 1:3))
        @test_throws ArgumentError Mooncake.prepare_gradient_cache(sum_abs2_badshape, cm)
    end

    @test Mooncake.friendly_tangent_cache(flat) isa
        Mooncake.FriendlyTangentCache{Mooncake.AsPrimal}

    # `copyto!(::ComponentVector, ::Mooncake.Tangent)` — required so that
    # `DifferentiationInterface.value_and_gradient!(::AutoMooncake, …)` can write a
    # Mooncake gradient back into a ComponentArray-shaped `grad` buffer. Without this
    # bridge the generic AbstractArray `copyto!` fallback tries to iterate the Tangent
    # and throws a MethodError. See Optimization.jl + AutoMooncake + ComponentArrays
    # repro that surfaced this.

    # (a) Flat-Array-backed CV: tangent_type is the ComponentArray type itself, so
    #     `t` is a `ComponentVector` and `getdata(t)` is its underlying `Vector{P}`.
    let
        cv = ComponentArray(a = randn(5), b = randn(3))
        t = Mooncake.zero_tangent(cv)
        copyto!(getdata(t), 1:8)
        out = similar(cv)
        copyto!(out, t)
        @test getdata(out) == collect(1.0:8.0)
        @test out.a == [1.0, 2.0, 3.0, 4.0, 5.0]
        @test out.b == [6.0, 7.0, 8.0]
    end

    # (b) ComponentMatrix (2D underlying storage) — same flat-Array signature, since
    #     `Matrix{P} <: Array{P}`.
    let
        cm = ComponentMatrix(zeros(2, 3), Axis(r = 1:2), Axis(c = 1:3))
        t = Mooncake.zero_tangent(cm)
        copyto!(getdata(t), reshape(1.0:6.0, 2, 3))
        out = similar(cm)
        copyto!(out, t)
        @test getdata(out) == reshape(1.0:6.0, 2, 3)
    end

    # (c) SubArray-backed CV (from `getproperty` on a nested parent): tangent nests
    #     a Tangent that mirrors the SubArray's `(parent, indices, offset1, stride1)`
    #     fields. As with the symmetric `_increment_subarray_fdata!` path, copy is only
    #     well-defined when the view fully covers its parent (because the SubArray
    #     indices are not recoverable from Mooncake tangent shape alone).
    let
        # Single-top-level-component CV: the inner sub-CV's view spans the entire
        # parent storage, so the full-cover guard succeeds.
        parent_cv = ComponentArray(u = ComponentArray(a = randn(3), b = randn(2)))
        sub_cv = parent_cv.u
        @assert sub_cv isa ComponentVector{Float64, <:SubArray}
        t = Mooncake.zero_tangent(sub_cv)
        copyto!(t.fields.data.fields.parent, 1:5)
        out = similar(sub_cv)              # flat-Array-backed CV
        @assert out isa ComponentVector{Float64, <:Array}
        copyto!(out, t)
        @test getdata(out) == collect(1.0:5.0)
        @test out.a == [1.0, 2.0, 3.0]
        @test out.b == [4.0, 5.0]
    end

    # (d) Partial-cover SubArray-backed CV: the inner sub-CV views only part of the
    #     parent storage. The full-cover guard fires with a clear ArgumentError rather
    #     than a confusing MethodError or silently producing wrong gradients.
    let
        parent_cv = ComponentArray(
            u = ComponentArray(a = randn(3), b = randn(2)), v = randn(5),
        )
        sub_cv = parent_cv.u
        @assert sub_cv isa ComponentVector{Float64, <:SubArray}
        t = Mooncake.zero_tangent(sub_cv)
        out = similar(sub_cv)
        @test_throws ArgumentError copyto!(out, t)
    end

    # Regression test for the tangent lifecycle (zero_tangent/randn_tangent/increment!!).
    let
        rng = MersenneTwister(42)
        x = ComponentArray(a = randn(rng, 3), b = randn(rng, 2))
        z = Mooncake.zero_tangent(x)
        @test getdata(z) == zeros(5)
        @test z isa typeof(x)

        t1 = Mooncake.randn_tangent(rng, x)
        t2 = Mooncake.randn_tangent(rng, x)
        d1, d2 = copy(getdata(t1)), copy(getdata(t2))
        summed = Mooncake.increment!!(t1, t2)
        @test summed === t1 # flat-Array-backed tangents increment in place
        @test getdata(summed) ≈ d1 + d2
    end
end
