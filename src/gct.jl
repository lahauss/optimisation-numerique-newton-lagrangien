using LinearAlgebra

"""
Approximation de la solution du problème 

    min qₖ(s) = s'gₖ + 1/2 s' Hₖ s, sous la contrainte ‖s‖ ≤ Δₖ

# Syntaxe

    s = gct(g, H, Δ; kwargs...)

# Entrées

    - g : (Vector{<:Real}) le vecteur gₖ
    - H : (Matrix{<:Real}) la matrice Hₖ
    - Δ : (Real) le scalaire Δₖ
    - kwargs  : les options sous formes d'arguments "keywords", c'est-à-dire des arguments nommés
        • max_iter : le nombre maximal d'iterations (optionnel, par défaut 100)
        • tol_abs  : la tolérence absolue (optionnel, par défaut 1e-10)
        • tol_rel  : la tolérence relative (optionnel, par défaut 1e-8)

# Sorties

    - s : (Vector{<:Real}) une approximation de la solution du problème

# Exemple d'appel

    g = [0; 0]
    H = [7 0 ; 0 2]
    Δ = 1
    s = gct(g, H, Δ, max_iter = 10)

"""
function gct(g::Vector{<:Real}, H::Matrix{<:Real}, Δ::Real; 
    max_iter::Int = 100, 
    tol_abs::Real = 1e-10, 
    tol_rel::Real = 1e-8)

    j = 0
    gj = g
    s = zeros(eltype(g), length(g))
    p = -g
    
    while j <= max_iter && norm(gj) > max(norm(g)*tol_rel, tol_abs)
        kappa = dot(p, H * p)
        
     if kappa <= 0

         sigma1 = (-2*dot(s, p) + sqrt((2*dot(s, p))^2 - 4*dot(p, p)*(dot(s, s) - Δ^2))) / (2*dot(p, p)) 
         sigma2 = (-2*dot(s, p) - sqrt((2*dot(s, p))^2 - 4*dot(p, p)*(dot(s, s) - Δ^2))) / (2*dot(p, p))   
         q1 = dot(g, s + sigma1 * p) + 0.5 * dot(s + sigma1 * p, H * (s + sigma1 * p)) 
         q2 =dot(g, s + sigma2 * p) + 0.5 * dot(s + sigma2 * p, H * (s + sigma2 * p)) 
            
         if q1 < q2
                return s + sigma1 * p                                                                                                                                    
         else
                return s + sigma2 * p
         end
        end

        alpha = dot(gj, gj)/kappa

        if norm(s + alpha * p) >= Δ
            sigma = (-2*dot(s, p) + sqrt((2*dot(s, p))^2 - 4*dot(p, p)*(dot(s, s) - Δ^2))) / (2*dot(p, p))
            return s + sigma * p
        end

      s = s + alpha * p
      gj_next = gj + alpha * (H * p)
      beta = dot(gj_next, gj_next) / dot(gj, gj)
      p = -gj_next + beta * p
      gj = gj_next
      j = j + 1
    
    end

return s
end