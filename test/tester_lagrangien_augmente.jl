using Test
using Plots
using LinearAlgebra

include("../test/fonctions_de_tests.jl")

"""
Tester l'algorithme du lagrangien augmenté

# Entrées

	- afficher : (Bool) affichage ou non des résultats de chaque test

# Les cas de test (dans l'ordre)

	- Newton 
    	• fct1 : x01, x02
	  	• fct2 : x03, x04
  	- gct
      	• fct1 : x01, x02
	  	• fct2 : x03, x04
	- Cauchy
		• fct1 : x01, x02
    	• fct2 : x03, x04

"""
function tester_lagrangien_augmente(LA::Function, afficher::Bool)

    println("Affichage des résultats des algorithmes : ", afficher, "\n")
    tol_erreur = 1e-4
    tol = 1e-5 
    
    # On va utiliser rc-gct comme algorithme principal pour les graphiques
    algos = ["rc-gct"] 

    f1 = fct1; gf1 = grad_fct1; Hf1 = hess_fct1; c1 = contrainte1; gc1 = grad_contrainte1; Hc1 = hess_contrainte1
    f2 = fct2; gf2 = grad_fct2; Hf2 = hess_fct2; c2 = contrainte2; gc2 = grad_contrainte2; Hc2 = hess_contrainte2
    
    x01 = pts2.x01
    x02 = pts2.x02
    x03 = pts2.x03
    x04 = pts2.x04

    Test.@testset "Lagrangien augmenté" begin 	

        Test.@testset "Avec $algo" for algo in algos

      
            x0 = x01
            x_sol, f_sol, flag, nb_iters, μs, λs, cnorms, gL_norms, gLA_norms = LA(f1, gf1, Hf1, c1, gc1, Hc1, x0, tol_abs=tol, tol_rel=tol, algo_noc=algo)
            
            if (afficher)
                afficher_resultats("LA et " * algo, "f1", x0, x_sol, f_sol, flag, nb_iters, sol_fct1_augm)
 
                println("   [Graph] Génération Q1/Q6 : Lambda et Mu")
                p1 = plot(μs, label="Mu (Penalité)", yaxis=:log, color=:red, xlabel="Itérations", title="Q1: Evolution des paramètres")
                plot!(twinx(), λs, label="Lambda (Multiplicateur)", color=:blue, legend=:bottomright)
                display(p1)

    
                println("   [Graph] Génération Q2 : Résidus")
                p2 = plot(cnorms, yaxis=:log, label="|c(x)|", marker=:circle, xlabel="Itérations", ylabel="Log scale", title="Q2: Convergence Faisabilité vs Stationnarité")
                plot!(gL_norms, yaxis=:log, label="||∇L|| (KKT)", marker=:square)
                display(p2)

                println("   [Graph] Génération Q5 : Influence de mu0")
                mu0_vals = [0.1, 1.0, 10.0, 100.0]
                p5 = plot(title="Q5: Influence de mu0 sur la contrainte", yaxis=:log, xlabel="Itérations", ylabel="|c(x)|")
                
                for m in mu0_vals
                    _, _, _, _, _, _, cs, _, _ = LA(f1, gf1, Hf1, c1, gc1, Hc1, x0, μ0=m, tol_abs=tol, tol_rel=tol, algo_noc=algo)
                    plot!(p5, cs, label="mu0 = $m")
                end
                display(p5)

                println("   [Graph] Génération Q7 : Influence de tau")
                tau_vals = [1.5, 2.0, 5.0, 10.0]
                iters_tau = []
                for t in tau_vals
                    _, _, _, nit, _, _, _, _, _ = LA(f1, gf1, Hf1, c1, gc1, Hc1, x0, τ=t, tol_abs=tol, tol_rel=tol, algo_noc=algo)
                    push!(iters_tau, nit)
                end
                p7 = bar(string.(tau_vals), iters_tau, title="Q7: Nombre itérations vs Tau", xlabel="Tau", ylabel="Nb Itérations", legend=false)
                display(p7)
            end
            Test.@test x_sol ≈ sol_fct1_augm atol=tol_erreur

            x_sol, f_sol, flag, nb_iters, _... = LA(f1, gf1, Hf1, c1, gc1, Hc1, x02, tol_abs=tol, tol_rel=tol, algo_noc=algo)
            Test.@test x_sol ≈ sol_fct1_augm atol=tol_erreur

            x_sol, f_sol, flag, nb_iters, _... = LA(f2, gf2, Hf2, c2, gc2, Hc2, x03, tol_abs=tol, tol_rel=tol, algo_noc=algo)
            Test.@test x_sol ≈ sol_fct2_augm atol=tol_erreur

            x_sol, f_sol, flag, nb_iters, _... = LA(f2, gf2, Hf2, c2, gc2, Hc2, x04, tol_abs=tol, tol_rel=tol, algo_noc=algo)
            Test.@test x_sol ≈ sol_fct2_augm atol=tol_erreur
        end
    end
end