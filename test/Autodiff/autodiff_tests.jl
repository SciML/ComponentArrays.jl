using ComponentArrays
import ChainRulesCore, FiniteDiff, ForwardDiff, ReverseDiff, Tracker, Zygote
using Optimisers, ArrayInterface
using Random: MersenneTwister
using Test

F(a, x) = sum(abs2, a) * x^3
F_idx_val(ca) = F(ca[Val(:a)], ca[Val(:x)])
F_idx_sym(ca) = F(ca[:a], ca[:x])
F_view_val(ca) = F(@view(ca[Val(:a)]), ca[Val(:x)])
F_view_sym(ca) = F(@view(ca[:a]), ca[:x])
F_prop(ca) = F(ca.a, ca.x)

ca = ComponentArray(a = [2, 3], x = 2.0)
truth = ComponentArray(a = [32, 48], x = 156)

@testset "$(nameof(F_))" for F_ in (F_idx_val, F_idx_sym, F_view_val, F_view_sym, F_prop)
    finite = FiniteDiff.finite_difference_gradient(F_, ca)
    @test finite ≈ truth

    forward = ForwardDiff.gradient(F_, ca)
    @test forward ≈ truth

    reverse = ReverseDiff.gradient(F_, ca)
    @test reverse ≈ truth

    tracker = Tracker.gradient(F_, ca)[1]
    @test tracker ≈ truth

    zygote_full = Zygote.gradient(F_, ca)[1]
    @test zygote_full ≈ truth

    @test ComponentArray(x = 4.0) ≈ Zygote.gradient(ComponentArray(x = 2)) do c
        (; c...).x^2
    end[1]

    # Issue #148
    ps = ComponentArray(; bias = rand(4))
    out = Zygote.gradient(x -> sum(x .^ 3 .+ ps.bias), Zygote.seed(rand(4), Val(12)))[1]
    @test out isa Vector{<:ForwardDiff.Dual}
end

@testset "Optimisers Update" begin
    ca_ = deepcopy(ca)
    opt_st = Optimisers.setup(Adam(0.01), ca_)
    gs_zyg = only(Zygote.gradient(F_idx_val, ca_))
    @test !(last(Optimisers.update(opt_st, ca_, gs_zyg)) ≈ ca)
    Optimisers.update!(opt_st, ca_, gs_zyg)
    @test !(ca_ ≈ ca)

    ca_ = deepcopy(ca)
    opt_st = Optimisers.setup(Adam(0.01), ca_)
    gs_rdiff = ReverseDiff.gradient(F_idx_val, ca_)
    @test !(last(Optimisers.update(opt_st, ca_, gs_rdiff)) ≈ ca)
    Optimisers.update!(opt_st, ca_, gs_rdiff)
    @test !(ca_ ≈ ca)
end

@testset "Projection" begin
    gs_ca = Zygote.gradient(sum, ca)[1]

    @test gs_ca isa ComponentArray
end

@testset "Higher Order" begin
    r = rand(Float32, 1, 128)
    ps = (; weight = rand(Float32, 1, 1), bias = rand(Float32, 1))
    ps2 = ComponentArray(ps)

    function loss_function(weight, bias, r)
        mz, back = Zygote.pullback(r) do r
            weight * r .+ bias
        end
        ep = only(back(ones(size(r))))
        return sum(mz) + sum(ep)
    end

    function loss_function(p, r)
        mz, back = Zygote.pullback(r) do r
            p.weight * r .+ p.bias
        end
        ep = only(back(ones(size(r))))
        return sum(mz) + sum(ep)
    end

    loss_function(ps2, r)

    ∂w, ∂b, ∂r = Zygote.jacobian(loss_function, ps.weight, ps.bias, r)

    ∂ps_ca, ∂r_ca = Zygote.jacobian(loss_function, ps2, r)

    @test ∂w[1] ≈ ∂ps_ca[1]
    @test ∂b[1] ≈ ∂ps_ca[2]
    @test ∂r ≈ ∂r_ca
end

function F_prop(x)
    @assert propertynames(x) == (:x, :y)
    return sum(abs2, x.x .- x.y)
end

@testset "Preserve Properties" begin
    x = ComponentArray(; x = [1.0, 5.0], y = [3.0, 4.0])

    gs_z = only(Zygote.gradient(F_prop, x))
    gs_rdiff = ReverseDiff.gradient(F_prop, x)

    @test gs_z ≈ gs_rdiff
end

@testset "Issues" begin
    function mysum(x::AbstractVector)
        y = ComponentVector(; x)
        z = ComponentVector(; z = x .^ 2)
        return sum(y) + sum(abs2, z)
    end

    Δ = only(Zygote.gradient(mysum, rand(10)))

    @test Δ isa AbstractVector{Float64}

    # Nested ComponentArray inside NamedTuple constructor (Zygote vs FiniteDiff).
    θ22 = ComponentArray(
        u = [1.0, 2.0],
        p = ComponentArray(W = [1.0 2.0; 3.0 4.0], b = [5.0, 6.0]),
    )
    function ctor_loss(θ)
        θ2 = ComponentArray(u = θ.u, p = θ.p, other = [7.0, 8.0, 9.0])
        return sum(abs2, θ2.u) + 3 * sum(θ2.p.W) + sum(abs2, θ2.p.b)
    end

    finite22 = FiniteDiff.finite_difference_gradient(ctor_loss, θ22)
    zygote22 = only(Zygote.gradient(ctor_loss, θ22))

    @test ComponentArray(zygote22) ≈ ComponentArray(finite22)

    # Direct getproperty_adjoint checks: fill composite tangents by name.
    θ_adj = ComponentArray(a = 5.0, p = ComponentArray(b = [1.0, 2.0], W = ones(2, 2)))
    p = θ_adj.p

    Δ_reordered = ChainRulesCore.Tangent{typeof(p)}(; W = ones(2, 2), b = [1.0, 2.0])
    _, g_reordered, _ = ComponentArrays.getproperty_adjoint(Δ_reordered, θ_adj, :p)
    @test g_reordered.a == 0.0
    @test g_reordered.p.b == [1.0, 2.0]
    @test g_reordered.p.W == ones(2, 2)

    Δ_zero = ChainRulesCore.Tangent{typeof(p)}(; b = ChainRulesCore.ZeroTangent(), W = ones(2, 2))
    _, g_zero, _ = ComponentArrays.getproperty_adjoint(Δ_zero, θ_adj, :p)
    @test g_zero.p.b == [0.0, 0.0]
    @test g_zero.p.W == ones(2, 2)

    Δ_missing = ChainRulesCore.Tangent{typeof(p)}(; W = ones(2, 2))
    _, g_missing, _ = ComponentArrays.getproperty_adjoint(Δ_missing, θ_adj, :p)
    @test g_missing.p.b == [0.0, 0.0]
    @test g_missing.p.W == ones(2, 2)

    θ_nest = ComponentArray(x = ComponentArray(y = p))
    Δ_nested = ChainRulesCore.Tangent{typeof(θ_nest.x)}(;
        y = ChainRulesCore.Tangent{typeof(p)}(; W = 2 .* ones(2, 2), b = [3.0, 4.0]),
    )
    _, g_nested, _ = ComponentArrays.getproperty_adjoint(Δ_nested, θ_nest, :x)
    @test g_nested.x.y.b == [3.0, 4.0]
    @test g_nested.x.y.W == 2 .* ones(2, 2)

    # Mixed Float32/Float64: promote eltype so Float64 values are not truncated.
    Δ_mixed = ChainRulesCore.Tangent{typeof(p)}(;
        b = Float32[1.0f0, 2.0f0], W = Float64[1.5 2.5; 3.5 4.5],
    )
    _, g_mixed, _ = ComponentArrays.getproperty_adjoint(Δ_mixed, θ_adj, :p)
    @test eltype(g_mixed) === Float64
    @test g_mixed.p.b == [1.0, 2.0]
    @test g_mixed.p.W == Float64[1.5 2.5; 3.5 4.5]

    # Float64 then Dual: promote to Dual (not MethodError Float64(::Dual)).
    D = typeof(ForwardDiff.Dual(1.0))
    Δ_dual = ChainRulesCore.Tangent{typeof(p)}(;
        b = [1.0, 2.0], W = ones(D, 2, 2),
    )
    _, g_dual, _ = ComponentArrays.getproperty_adjoint(Δ_dual, θ_adj, :p)
    @test eltype(g_dual) <: ForwardDiff.Dual
    @test g_dual.p.b == D[1.0, 2.0]
    @test g_dual.p.W == ones(D, 2, 2)

    # Thunked tangent fields must be unthunked before fill.
    Δ_thunk = ChainRulesCore.Tangent{typeof(p)}(;
        W = ChainRulesCore.@thunk(ones(2, 2)), b = [1.0, 2.0],
    )
    _, g_thunk, _ = ComponentArrays.getproperty_adjoint(Δ_thunk, θ_adj, :p)
    @test g_thunk.p.b == [1.0, 2.0]
    @test g_thunk.p.W == ones(2, 2)
end

@testset "Tracker untrack" begin
    ps = Tracker.param(ComponentArray(; a = rand(2)))
    @test eltype(getdata(ps)) <: Tracker.TrackedReal{Float64}

    ps_data = Tracker.data(ps)
    @test !(eltype(getdata(ps_data)) <: Tracker.TrackedReal{Float64})
    @test eltype(getdata(ps_data)) <: Float64
end

@testset "Tracker convert" begin
    nested = ComponentArray(
        a = 100.0,
        b = [4.0, 1.3],
        c = (a = (a = 1.0, b = [1.0, 4.4]), b = [0.4, 2.0, 1.0, 45.0]),
    )
    tr = Tracker.param(nested)
    converted = convert(typeof(nested), tr)
    @test converted.a == nested.a
end

@testset "ArrayInterface restructure TrackedArray" begin
    ps = ComponentArray(; a = rand(2), b = (; c = rand(2)))
    ps_tracked = Tracker.param(ps)
    @test ArrayInterface.restructure(ps, ps_tracked) isa
        ComponentVector{<:Any, <:Tracker.TrackedArray}
end

# Mooncake tests run only on Julia < 1.14: no released Mooncake loads on Julia 1.14
# (`Core.Compiler.WorldView` was removed in 1.14, and Mooncake 0.5.55+ cannot
# even resolve on 1.14-rc). Remove this gate once Mooncake supports 1.14.
if VERSION < v"1.14.0-"
    include(joinpath(@__DIR__, "mooncake", "mooncake_tests.jl"))
end
