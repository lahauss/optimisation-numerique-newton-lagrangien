using Test
using LinearAlgebra
using Plots 

include("../test/fonctions_de_tests.jl")

"""
Tester l'algorithme des régions de confiance avec le pas de Cauchy

# Entrées

   - afficher : (Bool) affichage ou non des résultats de chaque test

# les cas de test (dans l'ordre)

    - fct 1 : x011, x012
    - fct 2 : x021, x022, x023

"""
function tester_rc_cauchy(rc::Function, afficher::Bool)

    println("Affichage des résultats des algorithmes : ", afficher, "\n")

    # La tolérance utilisée dans les tests
    tol_erreur = 1e-2

    # 
    algo_pas = "cauchy"

    # l'ensemble de tests
    Test.@testset "RC et pas de Cauchy " begin

        # cas de test 1
        # Note : On utilise 'rest...' pour ignorer les retours supplémentaires (fs, deltas)
        x_sol, f_sol, flag, nb_iters, rest... = rc(fct1, grad_fct1, hess_fct1, pts1.x011, algo_pas=algo_pas)
        if (afficher)
            afficher_resultats("RC et " * algo_pas, "f1", pts1.x011, x_sol, f_sol, flag, nb_iters, sol_exacte_fct1)
        end
        Test.@test x_sol ≈ sol_exacte_fct1 atol=tol_erreur
        Test.@test flag == 2
        Test.@test nb_iters == 33

        # cas de test 2
        x_sol, f_sol, flag, nb_iters, rest...  = rc(fct1, grad_fct1, hess_fct1, pts1.x012, algo_pas=algo_pas)
        if (afficher)
            afficher_resultats("RC et " * algo_pas, "f1", pts1.x012, x_sol, f_sol, flag, nb_iters, sol_exacte_fct1)
        end
        Test.@test x_sol ≈ sol_exacte_fct1 atol=tol_erreur
        Test.@test flag == 2
        Test.@test nb_iters == 34

        # cas de test 3
        x_sol, f_sol, flag, nb_iters, rest... = rc(fct2, grad_fct2, hess_fct2, pts1.x021, algo_pas=algo_pas)
        if (afficher)
            afficher_resultats("RC et " * algo_pas, "f2", pts1.x021, x_sol, f_sol, flag, nb_iters, sol_exacte_fct2)
        end
        Test.@test x_sol ≈ sol_exacte_fct2 atol=tol_erreur
        Test.@test flag == 3
        Test.@test nb_iters == 5000

        # cas de test 4 (C'est ici qu'on fait les graphiques car ça converge bien)
        # On récupère explicitement xs, fs, deltas
        x_sol, f_sol, flag, nb_iters, xs, fs, deltas = rc(fct2, grad_fct2, hess_fct2, pts1.x022, algo_pas=algo_pas)
        
        if (afficher)
            afficher_resultats("RC et " * algo_pas, "f2", pts1.x022, x_sol, f_sol, flag, nb_iters, sol_exacte_fct2)

            # --- GRAPHIQUE QUESTION 3 (Fonction et Rayon) ---
            println("   [Graph] Génération Q3 : f(x) et Delta_k")
            p3 = plot(fs, yaxis=:log, label="f(x_k)", color=:blue, legend=:right,
                      xlabel="Itérations", ylabel="f(x) [log]", title="Q3: Evolution f(x) et Rayon")
            plot!(twinx(), deltas, label="Delta_k", color=:red, legend=:left,
                  ylabel="Rayon Delta", linestyle=:dash)
            display(p3)

            # --- GRAPHIQUE QUESTION 4 (Norme Gradient) ---
            println("   [Graph] Génération Q4 : Convergence Gradient")
            grad_norms = [norm(grad_fct2(x)) for x in xs]
            p4 = plot(0:length(grad_norms)-1, grad_norms, yaxis=:log, marker=:circle,
                      label="||g_k||", title="Q4: Norme du Gradient (Cauchy)",
                      xlabel="Itérations", ylabel="||g|| [log]")
            display(p4)

            # --- GRAPHIQUE QUESTION 5 (Paramètres Eta1) ---
            println("   [Graph] Génération Q5 : Influence Eta1 (Calculs supplémentaires...)")
            vals_eta = [0.05, 0.1, 0.25, 0.4]
            iters_eta = []
            for e in vals_eta
                # On ignore les sorties supplémentaires avec rest...
                _, _, _, ni, rest... = rc(fct2, grad_fct2, hess_fct2, pts1.x022, algo_pas=algo_pas, η1=e)
                push!(iters_eta, ni)
            end
            p5 = bar(string.(vals_eta), iters_eta, title="Q5: Influence de eta1",
                     xlabel="Valeur de eta1", ylabel="Nb Itérations", legend=false, color=:purple)
            display(p5)
        end

        Test.@test x_sol ≈ sol_exacte_fct2 atol=tol_erreur
        Test.@test flag == 0
        Test.@test nb_iters == 864

        # cas de test 5
        x_sol, f_sol, flag, nb_iters, rest... = rc(fct2, grad_fct2, hess_fct2, pts1.x023, algo_pas=algo_pas)
        if (afficher)
            afficher_resultats("RC et " * algo_pas, "f2", pts1.x023, x_sol, f_sol, flag, nb_iters, sol_exacte_fct2)
        end
        Test.@test x_sol ≈ sol_exacte_fct2 atol=tol_erreur
        Test.@test flag == 2
        Test.@test nb_iters == 4512

    end
end