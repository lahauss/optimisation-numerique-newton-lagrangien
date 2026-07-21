using LinearAlgebra
include("../src/newton.jl")
include("../src/regions_de_confiance.jl")
"""
Approximation d'une solution au problème 

    min f(x), x ∈ Rⁿ, sous la contrainte c(x) = 0,

par l'algorithme du lagrangien augmenté.

# Syntaxe

    x_sol, f_sol, flag, nb_iters, μs, λs = lagrangien_augmente(f, ∇f, ∇²f, c, ∇c, ∇²c, x0; kwargs...)

# Entrées

    - f      : (Function) la ftion à minimiser
    - ∇f     : (Function) le gradient de f
    - ∇²f    : (Function) la hessienne de f
    - c      : (Function) la c à valeur dans R
    - ∇c     : (Function) le gradient de c
    - ∇²c    : (Function) la hessienne de c
    - x0     : (Vector{<:Real}) itéré initial
    - kwargs : les options sous formes d'arguments "keywords"
        • max_iter  : (Int) le nombre maximal d'iterations (optionnel, par défaut 1000)
        • tol_abs   : (Real) la tolérence absolue (optionnel, par défaut 1e-10)
        • tol_rel   : (Real) la tolérence relative (optionnel, par défaut 1e-8)
        • λ0        : (Real) le multiplicateur de lagrange associé à c initial (optionnel, par défaut 2)
        • μ0        : (Real) le facteur initial de pénalité de la c (optionnel, par défaut 10)
        • τ         : (Real) le facteur d'accroissement de μ (optionnel, par défaut 2)
        • algo_noc  : (String) l'algorithme sans c à utiliser (optionnel, par défaut "rc-gct")
            * "newton"    : pour l'algorithme de Newton
            * "rc-cauchy" : pour les régions de confiance avec pas de Cauchy
            * "rc-gct"    : pour les régions de confiance avec gradient conjugué tronqué

# Sorties

    - x_sol    : (Vector{<:Real}) une approximation de la solution du problème
    - f_sol    : (Real) f(x_sol)
    - flag     : (Int) indique le critère sur lequel le programme s'est arrêté
        • 0 : convergence
        • 1 : nombre maximal d'itération dépassé
    - nb_iters : (Int) le nombre d'itérations faites par le programme
    - μs       : (Vector{<:Real}) tableau des valeurs prises par μk au cours de l'exécution
    - λs       : (Vector{<:Real}) tableau des valeurs prises par λk au cours de l'exécution
"""
function lagrangien_augmente(f::Function, ∇f::Function, ∇²f::Function, 
        c::Function, ∇c::Function, ∇²c::Function, x0::Vector{<:Real}; 
        max_iter::Int=1000, tol_abs::Real=1e-10, tol_rel::Real=1e-8,
        λ0::Real=2, μ0::Real=10, τ::Real=2, algo_noc::String="rc-gct")

    x = x0
    λ = λ0
    μ = μ0
    flag = -1
    iter = 0
    μs = [Float64(μ0)]
    λs = [Float64(λ0)]
    cnorms = Float64[]          
    grad_L_norms = Float64[] 
    grad_LA_norms = Float64[]   

   β = 0.9
   α = 0.1
   η_c = 0.1258925
   ϵ = 1.0 / μ
   η = η_c / (μ^α)
 while iter < max_iter
     LA(s)   = f(s) + λ * c(s) + (μ / 2) * c(s)^2
     ∇LA(s)  = ∇f(s) + (λ + μ * c(s)) * ∇c(s)
     ∇²LA(s) = ∇²f(s) + (λ + μ * c(s)) * ∇²c(s) + μ * (∇c(s) * ∇c(s)')

    #Resolution sous-probleme
     if algo_noc == "newton"
        x, _, _, _, _ = newton(LA, ∇LA, ∇²LA, x; tol_abs=ϵ, tol_rel=0.0)
      elseif algo_noc == "rc-cauchy"
        x, _, _, _, _ = regions_de_confiance(LA, ∇LA, ∇²LA, x; algo_pas="cauchy", tol_abs=ϵ, tol_rel=0.0)
      else    # rc-gct
        x, _, _, _, _ = regions_de_confiance(LA, ∇LA, ∇²LA, x; algo_pas="gct", tol_abs=ϵ, tol_rel=0.0)
       end
        push!(cnorms, abs(c(x)))
        push!(grad_L_norms, norm(∇f(x) + λ * ∇c(x)))
        push!(grad_LA_norms, norm(∇LA(x))) 
     if norm(∇f(x) + λ * ∇c(x)) <= max(tol_abs, tol_rel) && abs(c(x)) <= max(tol_abs, tol_rel)
        flag = 0
       break
     end

    #Mise a jour parametres
    if abs(c(x)) <= η
       λ = λ + μ * c(x)
       ϵ = ϵ / μ 
       η = η / (μ^β) 
    else
       μ = τ * μ
       ϵ = 1.0 / μ 
       η = η_c / (μ^α)
    end    
        
       iter += 1
       push!(μs, μ)
       push!(λs, λ) 
    end 
                        
    if iter == max_iter 
      flag = 1                 
     end
   
    return x, f(x), flag, iter, μs, λs, cnorms, grad_L_norms, grad_LA_norms
end