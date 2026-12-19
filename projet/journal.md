# Journal de validation

Une ligne par expérience, au fil de l'eau. Tous les choix (hyperparamètres, seuils, méthode retenue) se font
sur la validation ; rien ici ne concerne le test, qui n'est lu qu'une fois par `test_final.py`.

## Règles de décision fixées avant les résultats

- **YOLO, réglage A / C (16/12/2026, écrite avant l'entraînement de C)** : si mAP@0.5(C) >= mAP@0.5(A) - 0.02, on
  retient C (moins cher à entraîner, inférence CPU plus rapide) ; sinon on retient A. Avec 20 images de validation
  par classe, un écart de 0,01-0,02 est du bruit. Ce réglage unique servira à tous les entraînements YOLO du
  projet, référence complète comprise. L'essai B (640 px) n'est pas lancé : le budget GPU va aux défauts rares
  (environ 12 entraînements conditions × graines).

## Expériences

| Date | Membre | Partie | Méthode | Réf. / DL | Condition | Graine | Configuration | Métrique | Valeur (val) | Coût attendu (val) | Seuil | Commit | Retenue ? | Commentaire |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/12/2026 | Adem | P1 tôles | YOLOv8n (COCO → NEU), essai A | DL | complet | 0 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1805 s | mAP@0.5 | 0.783 | — | — | bb6c2bf | **oui** → `projet/modeles/yolo_complet.pt` (règle A / C : C < 0.783 - 0.02) | AP@0.5 par classe : crazing 0.561, inclusion 0.814, patches 0.956, pitted_surface 0.850, rolled-in_scale 0.626, scratches 0.892 ; mAP@0.5:0.95 = 0.460. best.pt = epoch 93. **Limite pour le rapport** : la courbe de validation montait encore à 100 epochs (mAP@0.5 0.575 à l'epoch 10, 0.734 à 50, 0.736 à 75, 0.783 à 100), le modèle n'est sans doute pas à son maximum. Inférence CPU (env. uv du prof, i7-14650HX, 16 threads, 120 images de val, batch 1) : médiane 14.4 ms/image (passes 31.6 / 14.4 / 13.3). Mêmes poids relus sur CPU : mAP@0.5 0.783 |
| 16/12/2026 | Adem | P1 tôles | YOLOv8n (COCO → NEU), essai C | DL | complet | 0 | imgsz 320, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1149 s | mAP@0.5 | 0.751 | — | — | bb6c2bf | non (0.751 < 0.763) ; poids supprimés | AP@0.5 par classe : crazing 0.486, inclusion 0.827, patches 0.906, pitted_surface 0.811, rolled-in_scale 0.596, scratches 0.882 ; mAP@0.5:0.95 = 0.441. C perd surtout sur crazing et patches. best.pt = epoch 76. Inférence CPU (mêmes conditions que A) : médiane 7.8 ms/image (passes 7.8 / 8.2 / 7.8) |
| 16/12/2026 | Adem | P1 tôles | YOLOv8n (COCO → NEU), réglage A, graine 1 | DL | complet | 1 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1510 s | mAP@0.5 | 0.751 | — | — | 57297fd | non (mesure du bruit de graine ; poids `yolo_complet_g1.pt` gardés pour les défauts rares et le test final) | AP@0.5 par classe : crazing 0.443, inclusion 0.799, patches 0.895, pitted_surface 0.838, rolled-in_scale 0.625, scratches 0.905 ; mAP@0.5:0.95 = 0.439 |
| 16/12/2026 | Adem | P1 tôles | YOLOv8n (COCO → NEU), réglage A, graine 2 | DL | complet | 2 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1454 s | mAP@0.5 | 0.756 | — | — | 57297fd | non (mesure du bruit de graine ; poids `yolo_complet_g2.pt` gardés pour les défauts rares et le test final) | AP@0.5 par classe : crazing 0.420, inclusion 0.815, patches 0.927, pitted_surface 0.874, rolled-in_scale 0.621, scratches 0.878 ; mAP@0.5:0.95 = 0.462 |
| 16/12/2026 | Adem | P1 tôles | **Synthèse** réglage A, graines 0, 1, 2 | DL | complet | 0, 1, 2 | imgsz 416, 100 epochs ; durées 1805, 1510, 1454 s | mAP@0.5 moyen ± écart-type (ddof=1) | 0.763 ± 0.018 | — | — | 57297fd | mesure de référence du réglage | min 0.751, max 0.783 ; AP@0.5 par classe : crazing 0.475 ± 0.076, inclusion 0.809 ± 0.009, patches 0.926 ± 0.030, pitted_surface 0.854 ± 0.018, rolled-in_scale 0.624 ± 0.002, scratches 0.892 ± 0.014 ; mAP@0.5:0.95 = 0.454 ± 0.013 |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 10 s, ACP 90 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,628 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 10 s, ACP 95 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,634 | — (#16) | — | p3-reference | non | meilleure le 16/12 ; remplacée le 17/12 par l'Isolation Forest avec recalage 30 s |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 10 s, ACP 99 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,634 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 10 s, 300 arbres, max_samples 256, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,394 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 10 s, 300 arbres, max_samples 2048, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,525 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 30 s, ACP 90 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,619 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 30 s, ACP 95 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,624 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 30 s, ACP 99 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,604 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 30 s, 300 arbres, max_samples 256, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,428 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 30 s, 300 arbres, max_samples 2048, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,455 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 60 s, ACP 90 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,588 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 60 s, ACP 95 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,593 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 60 s, ACP 99 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,584 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 60 s, 300 arbres, max_samples 256, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,408 | — (#16) | — | p3-reference | non |  |
| 16/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | fenêtre 60 s, 300 arbres, max_samples 2048, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,457 | — (#16) | — | p3-reference | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 10 s, ACP 90 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,549 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 10 s, ACP 95 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,541 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 10 s, ACP 99 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,529 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 10 s, 300 arbres, max_samples 256, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,597 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 10 s, 300 arbres, max_samples 2048, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,632 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, ACP 90 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,516 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, ACP 95 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,515 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, ACP 99 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,507 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, 300 arbres, max_samples 256, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,643 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, 300 arbres, max_samples 2048, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,649 | — (#16) | — | p3-autoencodeur | oui | meilleure référence (remplace l'ACP 10 s, 0,634, sans recalage) |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 60 s, ACP 90 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,494 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 60 s, ACP 95 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,493 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | ACP | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 60 s, ACP 99 % de variance | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,490 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 60 s, 300 arbres, max_samples 256, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,627 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 60 s, 300 arbres, max_samples 2048, résumé moyenne/écart-type/dernière valeur | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,622 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | sans recalage, fenêtre 16 s, Conv1D du TD 3 (code 8 canaux), 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,630 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | sans recalage, fenêtre 32 s, Conv1D du TD 3 (code 8 canaux), 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,623 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | sans recalage, fenêtre 60 s, Conv1D du TD 3 (code 8 canaux), 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,610 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur LSTM | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | sans recalage, fenêtre 16 s, LSTM 32 unités, 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,628 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur LSTM | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | sans recalage, fenêtre 32 s, LSTM 32 unités, 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,623 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 16 s, Conv1D du TD 3 (code 8 canaux), 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,643 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 32 s, Conv1D du TD 3 (code 8 canaux), 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,644 | — (#16) | — | p3-autoencodeur | oui | meilleur autoencodeur ; un peu sous la référence retenue (0,649) |
| 17/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 60 s, Conv1D du TD 3 (code 8 canaux), 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,611 | — (#16) | — | p3-autoencodeur | non |  |
| 17/12/2026 | Jawad | Pompes | Autoencodeur LSTM | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 16 s, LSTM 32 unités, 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,569 | — (#16) | — | p3-autoencodeur | non | le LSTM ne profite pas du recalage |
| 17/12/2026 | Jawad | Pompes | Autoencodeur LSTM | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 32 s, LSTM 32 unités, 30 époques, Adam 2e-3 | AP fenêtres, mêmes instants pour toutes les tailles (hasard 0,372) | 0,554 | — (#16) | — | p3-autoencodeur | non | le LSTM ne profite pas du recalage |
| 18/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, max_samples 2048 (#14) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 200 €), 16 expériences | 2 / 16 anomalies manquées, 20 fausses alertes (6,9 / h), délai médian 57,5 s (max 311 s) | 24 000 € | score >= 0,5652, k = 1 | p3-couts | non, remplacée le 19/12 | règle et coûts revus après la relecture de la PR #36 |
| 18/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 32 s (#15) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 200 €), 16 expériences | 3 / 16 anomalies manquées, 14 fausses alertes (4,8 / h), délai médian 81 s (max 317 s) | 32 800 € | score >= 0,1989, k = 20 | p3-couts | non | plus cher que la référence ; même choix pour les rapports 10, 50 et 200 |
| 18/12/2026 | Jawad | Pompes | Autoencodeur Conv1D, **3 graines** | DL | entraînement = normal (anomaly-free + 2 débuts) | 0, 1, 2 | recalage 30 s, fenêtre 32 s, 30 époques (#15) | AP fenêtres, mêmes instants (hasard 0,372) | 0,642 ± 0,004 (0,644, 0,637, 0,645) | 32 800 € / 43 400 € / 42 200 € | — | p3-couts | — | à égalité avec la référence (0,649) en AP ; plus cher qu'elle en coût pour les 3 graines |
| 19/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, max_samples 2048 (#14) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 300 €), alerte jusqu'à 10 s avant l'anomalie = détection, 16 expériences | 1 / 16 anomalies manquées (valve1_03), 20 fausses alertes (6,9 / h), délai médian 56 s (max 311 s) | 16 000 € | score >= 0,5617, k = 1 | p3-couts | **oui** | modèle du pipeline ; même choix pour les rapports de coût 10, 50 et 200 |
| 19/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | idem ; fenêtre d'avance de 60 s au lieu de 10 s | coût par événement (panne non vue 10 000 €, intervention inutile 300 €), alerte jusqu'à 60 s avant l'anomalie = détection, 16 expériences | 0 / 16 anomalies manquées, 24 fausses alertes (8,3 / h), délai médian -12 s, 9 anomalies « vues » en avance | 7 200 € | score >= 0,5274, k = 3 | p3-couts | non | avances dues au hasard, voir note (b) |
| 19/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 32 s (#15) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 300 €), alerte jusqu'à 10 s avant l'anomalie = détection, 16 expériences | 3 / 16 anomalies manquées, 13 fausses alertes (4,5 / h), délai médian 62 s (max 243 s) | 33 900 € | score >= 0,2040, k = 3 | p3-couts | non | plus cher que la référence ; même choix pour les rapports 10, 50 et 200 |
| 19/12/2026 | Jawad | Pompes | Autoencodeur Conv1D, **3 graines** | DL | entraînement = normal (anomaly-free + 2 débuts) | 0, 1, 2 | recalage 30 s, fenêtre 32 s, 30 époques (#15) | AP fenêtres, mêmes instants (hasard 0,372) ; coût comme ci-dessus | 0,642 ± 0,004 (0,644, 0,637, 0,645) | 33 900 € / 35 400 € / 33 300 € | — | p3-couts | — | à égalité avec la référence (0,649) en AP ; plus cher qu'elle en coût pour les 3 graines |

## Notes sur la synthèse des graines (réglage A, 16/12/2026)

Recalcul depuis le dépôt (résultats de chaque essai dans `projet/cache/essais_yolo/`, sans réentraîner) :

```
uv run python -c "from projet.toles.detecteur import synthese_graines; synthese_graines()"
```

- (a) L'essai C (0.751) est dans la fourchette des graines de A (0.751 à 0.783) : la différence A / C est du niveau
  du bruit de graine. On garde A selon la règle fixée avant l'essai C, sans la changer après coup.
- (b) La mesure de référence du réglage est la moyenne sur 3 graines (mAP@0.5 = 0.763 ± 0.018). Le 0.783 de la
  graine 0 (`yolo_complet.pt`, modèle du pipeline) est un tirage favorable.
- (c) crazing varie de 0.42 à 0.56 selon la graine : avec 20 images de validation par classe, un AP par classe est
  bien plus bruité que le mAP global.
- (d) best.pt est choisi sur la validation puis mesuré sur cette même validation : ces valeurs sont légèrement
  optimistes. La mesure non biaisée sera celle du test final.

## Notes sur le seuil des pompes (18/12/2026, revues le 19/12 après la relecture de la PR #36)

Recalcul depuis le dépôt (quelques minutes ; `--graines` réentraîne en plus l'autoencodeur sur 3 graines) :

```
uv run python -m projet.pompes.evaluation
```

- (a) Les coûts sont comptés par événement : une anomalie entière manquée, ou un déclenchement d'alerte en
  fonctionnement normal. Compter par seconde ferait valoir 400 pannes à une anomalie de 400 s. Valeurs : panne non
  vue 10 000 €, intervention inutile 300 € (proposition du groupe, 200 € le 18/12 ; à confirmer dans #1). Le choix
  du seuil ne change pas pour des rapports de 10, 50 ou 200.
- (b) Une alerte est jugée au moment où elle se déclenche. Une alerte allumée en permanence ne « voit » donc
  aucune anomalie (sinon, alerter tout le temps coûterait 0 €). Une alerte qui se déclenche au plus 10 s avant le
  début étiqueté compte comme détection (délai négatif) : l'étiquette est imprécise de quelques secondes, et on
  récupère ainsi 3 alertes à 2-4 s d'avance (other_05, other_06, other_08). Avec une fenêtre de 60 s, le coût
  tombe à 7 200 € et aucune anomalie n'est manquée, mais c'est un artefact : dans SKAB, l'anomalie est provoquée à
  un instant donné, rien ne peut l'annoncer une minute avant ; la grille choisit alors un seuil plus bas (8,3
  fausses alertes / h) et 9 anomalies sont « vues » en avance, contre environ 2 attendues par hasard. Valoriser
  l'avance (20 € par minute) ne changerait rien : au plus 10 s d'avance, soit moins de 4 € par anomalie.
- (c) En AP, la référence (0,649) et l'autoencodeur (0,642 ± 0,004 sur 3 graines) sont à égalité. En coût, la
  référence est moins chère (16 000 € contre 33 300 à 35 400 € selon la graine) : c'est elle qui sert dans le
  pipeline.
- (d) Les 20 fausses alertes de la référence sont toutes avant l'anomalie, sauf une (other_07), souvent des pics
  d'une seconde. Un k plus grand les filtrerait, mais ferait manquer valve1_04, vue sur une seule seconde, 311 s
  après le début. Manquée : valve1_03.
- (e) Limite pour le rapport : 6,9 fausses alertes par heure, c'est un déplacement inutile toutes les 9 minutes,
  beaucoup trop pour une usine. Le seuil reste rentable parce qu'une panne coûte autant que 33 interventions
  (n'alerter jamais : 160 000 €), mais en exploitation il faudrait un premier filtre (contrôle à distance des
  courbes avant de déplacer un technicien) ou un meilleur modèle.
- (f) Seuil, k et modèle sont choisis sur les mêmes 16 expériences que celles qui les mesurent, après 40 essais de
  réglage : ces coûts sont optimistes, le test tranchera. Avec 16 anomalies, une de plus ou de moins vaut 10 000 €.
- (g) Limite : le recalage suppose que chaque essai démarre en fonctionnement normal. En usine, il faudrait
  étalonner à chaque redémarrage de la pompe.
