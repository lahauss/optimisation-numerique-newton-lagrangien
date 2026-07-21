using Plots
using LinearAlgebra
using Test
include("../test/fonctions_de_tests.jl")
include("../src/newton.jl")

"""
Tester l'algorithme des régions de confiance avec le gradient conjugué tronqué

# Entrées

    - afficher : (Bool) affichage ou non des résultats de chaque test

# les cas de test (dans l'ordre)

    - fct 1 : x011, x012
    - fct 2 : x021, x022, x023

"""
function tester_rc_gct(rc::Function, afficher::Bool)

    println("Affichage des résultats des algorithmes : ", afficher, "\n")
    tol_erreur = 1e-2
    algo_pas = "gct"

    Test.@testset "RC et gct" begin

        x_sol, f_sol, flag, nb_iters, rest... = rc(fct1, grad_fct1, hess_fct1, pts1.x011, algo_pas=algo_pas)
        Test.@test x_sol ≈ sol_exacte_fct1 atol=tol_erreur
        Test.@test flag == 0

        x_sol, f_sol, flag, nb_iters, rest... = rc(fct1, grad_fct1, hess_fct1, pts1.x012, algo_pas=algo_pas)
        Test.@test x_sol ≈ sol_exacte_fct1 atol=tol_erreur
        Test.@test flag == 0

        x_sol, f_sol, flag, nb_iters, rest... = rc(fct2, grad_fct2, hess_fct2, pts1.x021, algo_pas=algo_pas)
        Test.@test x_sol ≈ sol_exacte_fct2 atol=tol_erreur
        Test.@test flag == 0

        x_sol, f_sol, flag, nb_iters, xs, fs, deltas = rc(fct2, grad_fct2, hess_fct2, pts1.x022, algo_pas=algo_pas)
        
        if (afficher)
            afficher_resultats("RC et " * algo_pas, "f2", pts1.x022, x_sol, f_sol, flag, nb_iters, sol_exacte_fct2)
            
            println("   [Graph] Génération Q5 : Norme Gradient (RC-GCT)")
            grad_norms = [norm(grad_fct2(x)) for x in xs]
            p5 = plot(0:length(grad_norms)-1, grad_norms, yaxis=:log, marker=:circle, label="||g_k||",
                      title="Q5: Convergence Gradient (RC-GCT)", xlabel="Itérations", ylabel="Norme (log)")
            display(p5)

            println("   [Graph] Génération Q6 : f(x) et Rayon de confiance")
            p6 = plot(fs, yaxis=:log, label="f(x)", color=:blue, ylabel="f(x) [log]", legend=:right, 
                      title="Q6: Evolution f(x) et Rayon", xlabel="Itérations")
            plot!(twinx(), deltas, label="Delta", color=:red, linestyle=:dash, ylabel="Rayon", legend=:left)
            display(p6)
        end
        Test.@test x_sol ≈ sol_exacte_fct2 atol=tol_erreur
        Test.@test flag == 0

        x_sol, f_sol, flag, nb_iters, rest... = rc(fct2, grad_fct2, hess_fct2, pts1.x023, algo_pas=algo_pas)
        Test.@test x_sol ≈ sol_exacte_fct2 atol=tol_erreur

        
        if (afficher)
            println("\n--- Q7 : Comparaison f1 (RC-GCT Delta=1e9 vs Newton) ---")
        
            x_rc, f_rc, flag_rc, iter_rc, _... = rc(fct1, grad_fct1, hess_fct1, pts1.x012, algo_pas=algo_pas, Δ0=1e9)
            println("RC-GCT (Delta=1e9) : nb_iters = $iter_rc, f_sol = $f_rc")

      
            x_new, f_new, flag_new, iter_new, _... = newton(fct1, grad_fct1, hess_fct1, pts1.x012)
            println("Newton             : nb_iters = $iter_new, f_sol = $f_new")
        end

    end
end