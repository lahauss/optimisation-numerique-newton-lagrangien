using Test
using LinearAlgebra

"""
Tester l'algorithme du Pas de Cauchy

# Entrées

    - cauchy : (Function) la fonction calculant le pas de Cauchy 
               Signature attendue : s = cauchy(g, H, Δ)

# Les cas de test (basés sur les 7 cas théoriques)

"""
function tester_cauchy(cauchy::Function)

    # Tolérance pour les comparaisons float
    tol = 1e-10

    Test.@testset "Pas de Cauchy" begin
        
          # 1. Gradient presque nul : ||g|| < epsilon => s = 0
       Test.@testset "Cas 1 : Gradient nul" begin
            g = [0.0; 0.0]
             H = [1.0 0.0; 0.0 1.0]
            Δ = 1.0
            s = cauchy(g, H, Δ)
            Test.@test s == [0.0; 0.0]
        end

        # 2. Cas SPD non saturé : g'Hg > 0 et le pas reste à l'intérieur
        # s = -(||g||^2 / g'Hg) * g
    Test.@testset "Cas 2 : Courbure positive, intérieur" begin
             g = [1.0; 0.0]        # ||g|| = 1
            H = [2.0 0.0; 0.0 2.0] # g'Hg = 2 > 0
             Δ = 2.0               # Pas théorique : - (1/2)*[1,0] = [-0.5, 0]. Norme = 0.5 < 2.0
          
          s = cauchy(g, H, Δ)
            s_theorique = -0.5 * g
            
            Test.@test s ≈ s_theorique atol=tol
            Test.@test norm(s) < Δ
        end

        # 3. Cas SPD saturé : g'Hg > 0 mais le pas sort de la région
        # s = -(Δ / ||g||) * g
        Test.@testset "Cas 3 : Courbure positive, saturé" begin
            g = [1.0; 0.0]        # ||g|| = 1
            H = [0.5 0.0; 0.0 0.5] # g'Hg = 0.5 > 0. Pas non borné serait -2*g (norme 2)
            Δ = 1.0               # Δ < 2, donc on sature
            
            s = cauchy(g, H, Δ)
            s_theorique = - (Δ / norm(g)) * g # = -1 * [1, 0]
            
            Test.@test s ≈ s_theorique atol=tol
           Test.@test norm(s) ≈ Δ atol=tol
        end

       # 4. Hessienne indéfinie avec g'Hg > 0, intérieur
         # H a des valeurs propres + et -, mais courbure positive direction g
        Test.@testset "Cas 4 : Indéfinie, courbure pos, intérieur" begin
        g = [1.0; 0.0]
           H = [2.0 0.0; 0.0 -2.0] # Indéfinie, mais g'Hg = 2 > 0
            Δ = 10.0
            
            s = cauchy(g, H, Δ)
            s_theorique = - (norm(g)^2 / (g'*H*g)) * g # -1/2 * g
            
            Test.@test s ≈ s_theorique atol=tol
            Test.@test norm(s) < Δ
        end

        # 5. Hessienne indéfinie avec g'Hg > 0, saturé
     Test.@testset "Cas 5 : Indéfinie, courbure pos, saturé" begin
            g = [1.0; 0.0]
            H = [2.0 0.0; 0.0 -2.0] # g'Hg = 2 > 0
            Δ = 0.1                 # Trop petit pour le pas naturel (0.5)
            
            s = cauchy(g, H, Δ)
            s_theorique = - (Δ / norm(g)) * g
            
            Test.@test s ≈ s_theorique atol=tol
            Test.@test norm(s) ≈ Δ atol=tol
        end

        # 6. Hessienne non définie positive avec g'Hg < 0 (Courbure négative)
        # On doit toucher la frontière : s = -(Δ / ||g||) * g
        Test.@testset "Cas 6 : Courbure négative" begin
            g = [1.0; 0.0]
            H = [-2.0 0.0; 0.0 2.0] # g'Hg = -2 < 0
            Δ = 1.0
            
            s = cauchy(g, H, Δ)
            s_theorique = - (Δ / norm(g)) * g
            
            Test.@test s ≈ s_theorique atol=tol
            Test.@test norm(s) ≈ Δ atol=tol
        end

        # 7. Cas dégénéré : g'Hg = 0 (Courbure nulle)
        # On doit toucher la frontière : s = -(Δ / ||g||) * g
     Test.@testset "Cas 7 : Courbure nulle" begin    
         g = [1.0; 0.0]
         H = [0.0 0.0; 0.0 2.0] # g'Hg = 0 
         Δ = 1.0    
            
      s = cauchy(g, H, Δ)   
         s_theorique = - (Δ / norm(g)) * g 
         Test.@test s ≈ s_theorique atol=tol
         Test.@test norm(s) ≈ Δ atol=tol
        end

    end
end