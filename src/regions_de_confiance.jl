using LinearAlgebra
include("../src/cauchy.jl")
include("../src/gct.jl")
"""
Approximation de la solution du problème min f(x), x ∈ Rⁿ.

L'algorithme des régions de confiance résout à chaque itération, un modèle quadratique
de la fonction f dans une boule (appelée la région de confiance) de centre l'itéré 
courant. Cette minimisation se fait soit par un pas de Cauchy ou par l'algorithme 
du gradient conjugué tronqué.

# Syntaxe

    x_sol, f_sol, flag, nb_iters, xs = regions_de_confiance(f, ∇f, ∇²f, x0; kwargs...)

# Entrées

    - f       : (Function) la fonction à minimiser
    - ∇f   : (Function) le gradient de la fonction f
    - ∇²f   : (Function) la hessienne de la fonction f
    - x0      : (Vector{<:Real}) itéré initial
    - kwargs  : les options sous formes d'arguments "keywords"
        • max_iter      : (Int) le nombre maximal d'iterations (optionnel, par défaut 5000)
        • tol_abs       : (Real) la tolérence absolue (optionnel, par défaut 1e-10)
        • tol_rel       : (Real) la tolérence relative (optionnel, par défaut 1e-8)
        • δ             : (Real) pour considérer ou non les tests de stagnation (optionnel, par défaut 1)
        • Δ0            : (Real) le rayon initial de la région de confiance (optionnel, par défaut 2)
        • Δmax          : (Real) le rayon maximal de la région de confiance (optionnel, par défaut 10)
        • γ1, γ2        : (Real) les facteurs de mise à jour de la région de confiance (optionnel, par défaut 0.5 et 2)
        • η1, η2        : (Real) les seuils pour la mise à jour de la région de confiance (optionnel, par défaut 0.25 et 0.75)
        • algo_pas      : (String) l'algorithme de calcul du pas - "cauchy" ou "gct" (optionnel, par défaut "gct")
        • max_iter_gct  : (Int) le nombre maximal d'iterations du GCT (optionnel, par défaut 2*length(x0))

# Sorties

    - x_sol : (Vector{<:Real}) une approximation de la solution du problème
    - f_sol : (Real) f(x_sol)
    - flag  : (Int) indique le critère sur lequel le programme s'est arrêté
        • 0  : convergence
        • 1  : stagnation du xk
        • 2  : stagnation du f
        • 3  : nombre maximal d'itération dépassé
    - nb_iters : (Int) le nombre d'itérations faites par le programme
    - xs    : (Vector{Vector{<:Real}}) les itérés

# Exemple d'appel

    f(x)=100*(x[2]-x[1]^2)^2+(1-x[1])^2
    ∇f(x)=[-400*x[1]*(x[2]-x[1]^2)-2*(1-x[1]) ; 200*(x[2]-x[1]^2)]
    ∇²f(x)=[-400*(x[2]-3*x[1]^2)+2  -400*x[1];-400*x[1]  200]
    x0 = [1; 0]
    x_sol, f_sol, flag, nb_iters, xs = regions_de_confiance(f, ∇f, ∇²f, x0, algo_pas="gct")

"""
function regions_de_confiance(f::Function, ∇f::Function, ∇²f::Function, x0::Vector{<:Real};
    max_iter::Int=5000, tol_abs::Real=1e-10, tol_rel::Real=1e-8, δ::Real=1, 
    Δ0::Real=2, Δmax::Real=10, γ1::Real=0.5, γ2::Real=2, η1::Real=0.25, η2::Real=0.75, algo_pas::String="gct",
    max_iter_gct::Int = 2*length(x0))

    #
    x_sol = x0
    f_sol = f(x_sol)
    flag  = -1
    nb_iters = 0
    xs = [Float64.(x0)] # vous pouvez faire push!(xs, xk) pour créer le vecteur des itérés (xs isa Vector{Vector{Float64}})

    xk = x0
    Δk = Δ0
    gk = ∇f(xk)
    Hk = ∇²f(xk)
    ng0= norm(∇f(x0))

    deltas = Float64[Δ0]       
    fs = Float64[f_sol]
    while true

        
        if norm(gk) <= max(tol_rel* ng0, tol_abs)
            flag = 0  
            break
        end 

        if nb_iters >= max_iter
            flag = 3
            break
        end

        if algo_pas == "gct"
            sk = gct(gk, Hk, Δk; max_iter=max_iter_gct, tol_abs=tol_abs, tol_rel=tol_rel)
        else
            sk = cauchy(gk, Hk, Δk; tol_abs=tol_abs)
        end


        # Calcul de rho
        f_xk = f(xk)
        rho_k = (f_xk - f(xk + sk)) / (-(dot(gk, sk) + 0.5 * dot(sk, Hk * sk)))

        if rho_k >= η1

            x_next = xk + sk

            #Prise en compte ou non des tests de stgantion
            if δ == 1
                #Stagnation de l'itéré 
                if norm(sk) <= max(tol_rel * norm(xk), tol_abs)
                    flag = 1
                #Stagnation de la fonction 
                elseif abs(f(xk + sk)- f_xk) <= max(tol_rel * abs(f_xk), tol_abs)
                    flag = 2
                end
            end
            
            xk = x_next
            gk = ∇f(xk)
            Hk = ∇²f(xk)
            push!(xs, xk)
        end

        # Si un flag de stagnation a été levé, on arrête  
        if flag != -1
            nb_iters += 1
            x_sol = xk
            break
        end  

        #Mise à jour de la région de confiance
        if rho_k >= η2

            Δk = min(γ2 * Δk, Δmax)
        elseif rho_k < η1

            Δk = γ1 * Δk
        end  
        push!(deltas, Δk)
        push!(fs, f(xk))
        nb_iters += 1
    end

    x_sol = xk
    f_sol = f(x_sol)


    return x_sol, f_sol, flag, nb_iters, xs, fs, deltas
end
