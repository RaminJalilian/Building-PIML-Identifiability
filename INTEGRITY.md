# Integrity

SHA-256 and size of every file in `data/`, `results/` and `figures/`. Every file except Figure 1 is
written by the code in `src/`; the last column gives the command (run from the repository root).

## Regenerating

```bash
python src/simulate.py                                     # data/: main building
python src/simulate_interior_mass.py                       # data/: building with interior mass
python src/experiment.py                                   # results/: main grid (270 runs)
python src/experiment.py --experiment starting_values      # results/starting_values/
python src/experiment.py --experiment temperature_weight   # results/temperature_weight/
python src/experiment.py --experiment v5_bounds            # results/v5_bounds/
python src/experiment.py --experiment interior_mass        # results/interior_mass/
python src/v5_bounds.py                                    # results/v5_bounds/
python src/identifiability.py                              # results/reference_checks/
python src/reference_checks.py                             # results/reference_checks/
python src/reference_checks.py --building interior_mass    # results/interior_mass/
python src/dynamic_calibration.py --data clean             # results/reference_checks/
python src/dynamic_calibration.py --data measured          # results/reference_checks/
python src/dynamic_calibration.py --data measured --building interior_mass   # results/interior_mass/
python src/retrofit.py                                     # results/retrofit/
python src/make_tables.py                                  # results/tables/
python src/make_figures.py                                 # figures/ (Figures 2 to 8)
```

## Identifiable quantities

With the internal gains known, the quasi-static load depends on the three resistances only through two
coefficients (Equations 6 and 7 of the paper):

- theta_T = 1/R_s + 1/R_inf, with R_s = R_zw + R_wo (total heat-loss coefficient); true value 3164.835 W/K
- theta_I = alpha_sa/R_s + (1 - alpha_win) A_eff R_wo/R_s (solar coefficient); true value 54.031 m2

The meter identifies these two coefficients, not the individual resistances R_zw, R_wo and R_inf. The
heat capacities C_z and C_w do not enter the quasi-static load.

## Files

| File | Bytes | SHA-256 | Written by |
|---|---:|---|---|
| `data/interior_mass_dataset.csv` | 515143 | `2c1a9646a439e42191b09ed27ddf5babe838550709d2630aabbdb9572cf70f31` | `python src/simulate_interior_mass.py` |
| `data/interior_mass_sensing_S1.csv` | 316506 | `c90d2cf9c5c95e5bab035b5873d83f3334b09f752f45bef324ba1a2b8635a2ab` | `python src/simulate_interior_mass.py` |
| `data/sensing_S1.csv` | 316934 | `641ba937b556068876ec6f4c0bd0af781b1bf93004fbb1e07c2d76ad0f66f439` | `python src/simulate.py` |
| `data/sensing_S2.csv` | 320481 | `21cd74781c484cc3b6ef226cedabeb66e8270222bfa6c0a9266cc05eca2a5263` | `python src/simulate.py` |
| `data/sensing_S3.csv` | 354740 | `82bf5f099ec840bcd8d36c5dc5f4b40263f67d7808d788f7759c54cafa5d051f` | `python src/simulate.py` |
| `data/synthetic_dataset.csv` | 475463 | `0beb6e9cfef0233f8ae314c6134730e54bf1347fe3019209b77346a1797d54d7` | `python src/simulate.py` |
| `results/interior_mass/dynamic_baseline_measured_best_load.npy` | 17408 | `08d77bef25e61cd9fcfd0c6a337397c50a3a1b3e0715288f6af331f3e5cd6a11` | `python src/dynamic_calibration.py --data measured --building interior_mass` |
| `results/interior_mass/dynamic_baseline_measured_report.txt` | 4577 | `2ebcb3b536999ded7dd5e40699293ffa4d45efa1bfb786eac9860053f209cd9d` | `python src/dynamic_calibration.py --data measured --building interior_mass` |
| `results/interior_mass/dynamic_baseline_measured_starts.csv` | 6227 | `8b93a948dfbc6e123f545e359f6506b1b36353f27d4a3743297135abbf2e27fd` | `python src/dynamic_calibration.py --data measured --building interior_mass` |
| `results/interior_mass/dynamic_baseline_measured_summary.json` | 2167 | `075cff4111846f734505104f454e1326db9882adee23844205ea9de0d2660eec` | `python src/dynamic_calibration.py --data measured --building interior_mass` |
| `results/interior_mass/interior_mass_generator_report.txt` | 1179 | `eb47cd8893f7c5b4291624ee3e53739c0e29e41cd63bb8344f5c14a0462a6378` | `python src/simulate_interior_mass.py` |
| `results/interior_mass/interior_mass_generator_summary.json` | 1332 | `1e643f1a7463b32d387fbe6e223e73525c7f0401a91772ccecc6bf77b3982a2d` | `python src/simulate_interior_mass.py` |
| `results/interior_mass/one_solver_report.txt` | 2305 | `63a247f7e8d2a89267eed93a635dde4a9ae961a13333e7ab74c156d31ac021ac` | `python src/reference_checks.py --building interior_mass` |
| `results/interior_mass/one_solver_starts.csv` | 66545 | `ff0d1094ed525ee180fb3549a872061e40b3f87d689084343f9ecdd816708dbb` | `python src/reference_checks.py --building interior_mass` |
| `results/interior_mass/one_solver_summary.json` | 3961 | `b84ebb4590c3f84866388f15413092832df46362b114bbb5018137dba254c053` | `python src/reference_checks.py --building interior_mass` |
| `results/interior_mass/results_aggregated.csv` | 2029 | `c6738bbcd86c92051614ca6b2755cec8777866472c7e254f3c6eeb4329d96647` | `python src/experiment.py --experiment interior_mass` |
| `results/interior_mass/results_all.json` | 446416 | `ba04d2bb6c1b9f6a00683f2ca3a53eca8354227737274fa966e8642954fea5c4` | `python src/experiment.py --experiment interior_mass` |
| `results/interior_mass/results_summary_seeds.csv` | 5742 | `121e26355ac583f2cedfdd41b64f68eeb41f31cede20471b0c3065fa6c58b959` | `python src/experiment.py --experiment interior_mass` |
| `results/reference_checks/dynamic_baseline_clean_best_load.npy` | 17408 | `1fb2b672fef432a9b4986f8c5220fbaaa429351ab0c1ac627839fc5e8a9a482b` | `python src/dynamic_calibration.py --data clean` |
| `results/reference_checks/dynamic_baseline_clean_report.txt` | 4622 | `93d515ec1c7ab72a9ada884d2f82908e69e1970882a604cbc39f5368914e0a04` | `python src/dynamic_calibration.py --data clean` |
| `results/reference_checks/dynamic_baseline_clean_starts.csv` | 6213 | `feb5bdc7c7ede1604f30426effc4184997535eb5355a2c167eee8df9fe056875` | `python src/dynamic_calibration.py --data clean` |
| `results/reference_checks/dynamic_baseline_clean_summary.json` | 2167 | `5e0ad06aa05788c75e9f8d6964ec598c936a8e258ddb631ad99780220f6d467d` | `python src/dynamic_calibration.py --data clean` |
| `results/reference_checks/dynamic_baseline_measured_best_load.npy` | 17408 | `ad89a1481e78fc87f6c5c0f7eb81f29455c034d6a2f19cfd8a40ab9bc2fc41fc` | `python src/dynamic_calibration.py --data measured` |
| `results/reference_checks/dynamic_baseline_measured_report.txt` | 4663 | `3999f6b5155d146f6a06df319f49f14b7b69ae01fc7f55fa38c9cb8b3941257a` | `python src/dynamic_calibration.py --data measured` |
| `results/reference_checks/dynamic_baseline_measured_starts.csv` | 6212 | `4a6babfc6aca3e12109736c39f7073f8971cbb310ecb1e09e51713f1e70f5885` | `python src/dynamic_calibration.py --data measured` |
| `results/reference_checks/dynamic_baseline_measured_summary.json` | 2336 | `e2fa5fc0f783ee83e6bdc29924dde8d1ea121e89f8e7a3a14a90dba9f78c3aed` | `python src/dynamic_calibration.py --data measured` |
| `results/reference_checks/equivalence_family.csv` | 120761 | `42bf98b139ecd356fec1605741d0078c1aaa3779109fae240d056fb8a45c2587` | `python src/identifiability.py` |
| `results/reference_checks/identifiability_report.txt` | 2519 | `6e539db9d9d8ec2dbcb06f8e182b16bf07153afed1ff1047e88c6b7af5880f40` | `python src/identifiability.py` |
| `results/reference_checks/identifiability_summary.json` | 3469 | `03d8ddca331255c4c539a4a6e8c5704f6d9f22d1dfda1cddc9efde3af81c4f52` | `python src/identifiability.py` |
| `results/reference_checks/least_squares_multistart.csv` | 37708 | `94336f9d7de866c9e557f5e29ed7f21d566cb450f97670770cde4f2fd2ec1caf` | `python src/reference_checks.py` |
| `results/reference_checks/least_squares_report.txt` | 3591 | `b54a20891fb27599fe3e8ecec11dcfc0a93ddfe991bac2eaf89e854b12199b18` | `python src/reference_checks.py` |
| `results/reference_checks/least_squares_summary.json` | 3146 | `5c5085c44d589bd50fb95cf336c299d8290c290f987b66e45b5f9284571b551e` | `python src/reference_checks.py` |
| `results/reference_checks/one_solver_report.txt` | 2284 | `ce7de3f778d8b5e05d8f544c5c7a9e2e0d1c10924b5bd65a5fde8cfe5ba5e6c6` | `python src/reference_checks.py` |
| `results/reference_checks/one_solver_starts.csv` | 66805 | `66ea9a7dc43a7d98bcefca002a77c7b51bc63bcc40d487635a46b33e263a08d7` | `python src/reference_checks.py` |
| `results/reference_checks/one_solver_summary.json` | 3960 | `f60a02c04fd627956a10d311bb1d22ff65d90780f333fb88435c50667aebb1cf` | `python src/reference_checks.py` |
| `results/results_aggregated.csv` | 28854 | `9345e73f20262937e4360277c7674eea7a06987becd4a7c135793eabb21a516a` | `python src/experiment.py` |
| `results/results_all.json` | 17301981 | `998a307a649e97683a9a742f43a99f0caed87b209f5d53813aa5d8370d996a11` | `python src/experiment.py` |
| `results/results_summary.csv` | 36987 | `80994d5bdb1029ab39dd24db8137e7cbe7a7d11095c332eb9dbb7c363ca90259` | `python src/experiment.py` |
| `results/results_summary_seeds.csv` | 182031 | `97b78d48ab5d453ebf88da4265ff1cfb087f342bcf13e991dde9e291edb1fedf` | `python src/experiment.py` |
| `results/retrofit/retrofit_aggregated.csv` | 808 | `87b07eaef5a622faa02e5de5960ff6e1bc82fd96521039a76d96d4a67067d210` | `python src/retrofit.py` |
| `results/retrofit/retrofit_hot_week.csv` | 12326 | `d8016f726f83e16d1b10a189436b6b4dea8b12418e7519dc106cf0de6ae6d864` | `python src/retrofit.py` |
| `results/retrofit/retrofit_hot_week.json` | 584 | `273d7054dde51c4282fab99506d33592e16659f8e9e674385bf062a5e7b1c192` | `python src/retrofit.py` |
| `results/retrofit/retrofit_report.txt` | 3973 | `14840b8ac7433473aa610471a96ad933107a22efd7411750abc00de9f8bb6968` | `python src/retrofit.py` |
| `results/retrofit/retrofit_runs.csv` | 7759 | `5655d77d7f09bb8f3bbcbefcfb1fd3b2c647443543a5030f07cf7ff74fd52f55` | `python src/retrofit.py` |
| `results/retrofit/retrofit_summary.json` | 333 | `efed8c45e88a9edd19faae46a65277010e2aae80021e3a543a149b325f940781` | `python src/retrofit.py` |
| `results/starting_values/results_aggregated.csv` | 7017 | `a7cf33060ba2270c3eb9ac7a404f70330fbd5c1927dc978d1eeb874bdb5462ea` | `python src/experiment.py --experiment starting_values` |
| `results/starting_values/results_all.json` | 3634188 | `9efbc930477064104aaf5708eaa7f962e23cffe1e92fd26b4f65f3f4073c5c87` | `python src/experiment.py --experiment starting_values` |
| `results/starting_values/results_summary_seeds.csv` | 40144 | `f52485794d480da107f23c70a62e1a2323fa7ad2d06043b41826a6072e55df19` | `python src/experiment.py --experiment starting_values` |
| `results/tables/conditioning.csv` | 392 | `1753f91028296a97427a8c472c4bba5d1a743702c8ff3a9a146eb25d34e7512b` | `python src/make_tables.py` |
| `results/tables/interior_mass.csv` | 1093 | `340970c5ff200792f5084f865731897e87daf04e0900ec55f9b864a1379eb056` | `python src/make_tables.py` |
| `results/tables/starting_values.csv` | 1326 | `a6ad0876d713fa8f1a92b7da01f36b6a20534798c25fe35c54f088b408df5af9` | `python src/make_tables.py` |
| `results/tables/table4_prediction_accuracy.csv` | 584 | `a7b54d86d75ac8815754b7258acfae4c676ad8779210764499ba63b3a170270b` | `python src/make_tables.py` |
| `results/tables/table5_coefficient_recovery.csv` | 339 | `ba81ddd2489c8bb4b149934bd95971154396ec633f83f49341c5f416e2361dc5` | `python src/make_tables.py` |
| `results/tables/table6_reference_checks.csv` | 1319 | `1ebd845adfdb4be4219ec703faacbf78bc032432b8abaad3e0ef767daebdc027` | `python src/make_tables.py` |
| `results/tables/table7_v5_bounds.csv` | 694 | `41988fb2bbe3eb2428843e775ecb14272a312c225b3e5372e4e8d0ca7d30dd3d` | `python src/make_tables.py` |
| `results/tables/temperature_weight.csv` | 542 | `18d2c5e5d7885ece70baa4291834aa4200ec4303d3cba45d526ef71ff1db1e9b` | `python src/make_tables.py` |
| `results/tables/v3_against_v4f.csv` | 1003 | `83147f37f8dcbf4749f5ce9dea37ebb71af277c0f2d3f13dd9b4a0bc5cbc3e42` | `python src/make_tables.py` |
| `results/temperature_weight/results_aggregated.csv` | 2360 | `0c23ccb3a5633181532c314b6a7276c5bec58e3ccc74f4aa1abde81971710416` | `python src/experiment.py --experiment temperature_weight` |
| `results/temperature_weight/results_all.json` | 799486 | `dd9a092fe16965f243e23492bc0502fd7cfcfd47277fb50314c12dd0fc8ada62` | `python src/experiment.py --experiment temperature_weight` |
| `results/temperature_weight/results_summary_seeds.csv` | 10085 | `757cb9fed10df46bf963cac2684fe689cfcf230f19e78dcc2c8e65ad4b18d692` | `python src/experiment.py --experiment temperature_weight` |
| `results/v5_bounds/results_aggregated.csv` | 5125 | `0912ed2be3bbc0b8535dd869c4eed73cc62f87217d9d0b809f4bafa19a0c36c0` | `python src/experiment.py --experiment v5_bounds` |
| `results/v5_bounds/results_all.json` | 2480243 | `6e8f69e74e035891dab431db07399b6fb7bc19e2b82e7479e53c2495dc8f7b54` | `python src/experiment.py --experiment v5_bounds` |
| `results/v5_bounds/results_summary_seeds.csv` | 24294 | `fecd7565acf7ad2a85e3b00caf5022270a8178999cf0ccb41dca5a25f5d81ac0` | `python src/experiment.py --experiment v5_bounds` |
| `results/v5_bounds/v5_bounds_smallest_error.csv` | 1081 | `6faabe1362edca59cd4eaa6b942863c4e0345633ac2d9b3c11396b1e1534a12e` | `python src/v5_bounds.py` |
| `results/v5_bounds/v5_bounds_smallest_error_report.txt` | 1995 | `854d12879350bceb702bebabe62324e928df02f434b124902fdf868d35aa29f9` | `python src/v5_bounds.py` |
| `results/v5_bounds/v5_bounds_smallest_error_summary.json` | 2489 | `4d22302cfe53b2cfad9adbc20ab6c17b1f293a574d180132e460432c9808a96b` | `python src/v5_bounds.py` |
| `figures/fig1_schematic.png` | 929881 | `d8c41d2ffbf107f08c54eab953be4b5503d4db0ed0d9fe1552c3a3938d246925` | `drawing` |
| `figures/fig2_synthetic_data.pdf` | 46333 | `d7f74247a9c469bd3404eeaa9e5ab5ee49e81883b15c4c27d5bff3900db37fb5` | `python src/make_figures.py` |
| `figures/fig2_synthetic_data.png` | 969122 | `5d9df9b7532e228314a9fd48e8dc88da2627e031085ea7618d86e6d10d5e22a2` | `python src/make_figures.py` |
| `figures/fig3_prediction_accuracy.pdf` | 52687 | `84c991a675555fd62092fa55555c703f64a7cea74c8b307635f63b4c71ee700c` | `python src/make_figures.py` |
| `figures/fig3_prediction_accuracy.png` | 337715 | `c4ef669fd74c58236dd9d18e29f425e66239c93bfb91037b911958056f258581` | `python src/make_figures.py` |
| `figures/fig4_prediction_residuals.pdf` | 44803 | `ad4a3ee554bd06194c6132aceccc4bdc429eda2f79f51f9181f2612703914905` | `python src/make_figures.py` |
| `figures/fig4_prediction_residuals.png` | 729015 | `faac8c9c84ee05451a52018ff07aeb9b35fc82489951f921265c6e631d37e4cf` | `python src/make_figures.py` |
| `figures/fig5_coefficient_recovery.pdf` | 47775 | `2ecb9125d1c86930d6c113d35a60525f213931c8dd5c68d67ff14bae466bca13` | `python src/make_figures.py` |
| `figures/fig5_coefficient_recovery.png` | 380319 | `411761b431d6c31a173892ec074e9bd3ec6f1e73d5bf9c76b6b068da0e923d82` | `python src/make_figures.py` |
| `figures/fig6_accuracy_vs_recovery.pdf` | 56452 | `54c6df6f754c3943acfd88580201f388bbf63704b701dd860cafc43fb56f371c` | `python src/make_figures.py` |
| `figures/fig6_accuracy_vs_recovery.png` | 362227 | `e7f0b7eff899ada0b8db9c2768e198ac5b88c6c00ed78f6250ec6868cd104606` | `python src/make_figures.py` |
| `figures/fig7_sensing.pdf` | 35700 | `d777dd7f568a7ed5b941f8d68e611e7f244bace9a9032da9a1b285cdfe6f6a43` | `python src/make_figures.py` |
| `figures/fig7_sensing.png` | 350059 | `67d9c6c00096dec3cb33b20ebb35600b503253b6369afa8e70b002a9f851672a` | `python src/make_figures.py` |
| `figures/fig8_retrofit.pdf` | 57327 | `da5a0d9f88c7973eaeffd47c5bd521c58ff4697bb6e80a574166a8ffe7198305` | `python src/make_figures.py` |
| `figures/fig8_retrofit.png` | 777647 | `4d0f702132c7af9cea5380711016e509f3921767200c24f69838b5c02048a702` | `python src/make_figures.py` |
