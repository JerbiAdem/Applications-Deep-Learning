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
| 17/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, sans solution | DL | scratches réduit à 15 images d'entraînement (base) | 0 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1099 s ; liste `projet/cache/rares/scratches15_g0.json` | AP@0.5 scratches | 0.740 | — | — | p1-rares-base | non (condition « réduit » de #13) | mAP@0.5 = 0.724 ; AP@0.5 par classe : crazing 0.426, inclusion 0.754, patches 0.931, pitted_surface 0.892, rolled-in_scale 0.604, scratches 0.740 ; mAP@0.5:0.95 = 0.421. Perte scratches face au complet de même graine : +0.153 |
| 17/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, sans solution | DL | scratches réduit à 15 images d'entraînement (base) | 1 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1115 s ; liste `projet/cache/rares/scratches15_g1.json` | AP@0.5 scratches | 0.713 | — | — | p1-rares-base | non (condition « réduit » de #13) | mAP@0.5 = 0.729 ; AP@0.5 par classe : crazing 0.424, inclusion 0.787, patches 0.938, pitted_surface 0.888, rolled-in_scale 0.627, scratches 0.713 ; mAP@0.5:0.95 = 0.421. Perte scratches face au complet de même graine : +0.192 |
| 17/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, sans solution | DL | scratches réduit à 15 images d'entraînement (base) | 2 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1101 s ; liste `projet/cache/rares/scratches15_g2.json` | AP@0.5 scratches | 0.711 | — | — | p1-rares-base | non (condition « réduit » de #13) | mAP@0.5 = 0.747 ; AP@0.5 par classe : crazing 0.583, inclusion 0.742, patches 0.940, pitted_surface 0.876, rolled-in_scale 0.631, scratches 0.711 ; mAP@0.5:0.95 = 0.433. Perte scratches face au complet de même graine : +0.167 |
| 17/12/2026 | Adem | P2 rares | **Synthèse** complet / réduit (base), graines 0, 1, 2 | DL | complet / scratches 15 | 0, 1, 2 | imgsz 416, 100 epochs | perte d'AP@0.5 scratches (complet - réduit), moyenne ± écart-type (ddof=1) | 0.171 ± 0.020 | — | — | p1-rares-base | mesure de la perte | AP@0.5 scratches : complet 0.892 ± 0.014, réduit 0.721 ± 0.016 ; pertes par graine +0.153 / +0.192 / +0.167. mAP@0.5 : complet 0.763 ± 0.018, réduit 0.734 ± 0.012, perte 0.030 ± 0.026 (+0.059 / +0.021 / +0.008). Perte des autres classes : crazing -0.003 ± 0.150, inclusion 0.048 ± 0.032, patches -0.011 ± 0.034, pitted_surface -0.032 ± 0.025, rolled-in_scale 0.003 ± 0.017 |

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

## Notes sur les défauts rares, sans solution (17/12/2026)

Recalcul depuis le dépôt (`projet/cache/essais_yolo/scratches15_base_g*.json` et les essais complets, sans réentraîner) :

```
uv run python -c "from projet.toles.detecteur import comparaison_rares; comparaison_rares()"
```

- (a) Réduire scratches à 15 images d'entraînement fait perdre 0.171 ± 0.020 d'AP@0.5 sur scratches (0.892 → 0.721).
  La perte est nette à chaque graine (+0.153 / +0.192 / +0.167), bien au-delà de la dispersion entre graines du
  complet (± 0.014) : ce n'est pas du bruit.
- (b) Le mAP@0.5 global ne baisse que de 0.030 ± 0.026, et la perte de la graine 2 (+0.008) est dans le bruit du
  mAP global. Cette perte vient presque entièrement de scratches (0.171 / 6 classes ≈ 0.028) : le mAP global
  cache la perte sur le défaut rare, il faut suivre l'AP de scratches.
- (c) Les autres classes : crazing (-0.003 ± 0.150) et rolled-in_scale (0.003 ± 0.017) ne bougent pas en moyenne.
  inclusion perd aux trois graines (0.048 ± 0.032) et pitted_surface gagne aux trois graines (perte -0.032 ±
  0.025) ; avec 20 images de validation par classe, ces écarts restent du même ordre que le bruit par classe et ne
  permettent pas de conclure.
- (d) Même avec 15 images, scratches reste à 0.721 d'AP@0.5, au-dessus de crazing et rolled-in_scale avec toutes
  leurs images : la perte que les solutions de #12 doivent regagner est de 0.171 en moyenne.
