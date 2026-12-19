# Journal de validation

Une ligne par expérience, au fil de l'eau. Tous les choix (hyperparamètres, seuils, méthode retenue) se font
sur la validation ; rien ici ne concerne le test, qui n'est lu qu'une fois par `test_final.py`.

## Règles de décision fixées avant les résultats

- **YOLO, réglage A / C (16/12/2026, écrite avant l'entraînement de C)** : si mAP@0.5(C) >= mAP@0.5(A) - 0.02, on
  retient C (moins cher à entraîner, inférence CPU plus rapide) ; sinon on retient A. Avec 20 images de validation
  par classe, un écart de 0,01-0,02 est du bruit. Ce réglage unique servira à tous les entraînements YOLO du
  projet, référence complète comprise. L'essai B (640 px) n'est pas lancé : le budget GPU va aux défauts rares
  (environ 12 entraînements conditions × graines).
- **Tôles, seuil au coût minimal (19/12/2026, écrite avant le balayage)** : chaque YOLO a son seuil, celui qui
  minimise le coût total sur la validation parmi tous les scores observés ; à égalité, le seuil le plus bas (il
  protège mieux contre le défaut livré, l'erreur la plus chère). La classe d'une tôle est celle de son image (même
  étiquette que le SVM) ; la règle « tout type présent » n'est affichée qu'en complément.
- **Défauts rares, référence sans deep learning en mode réduit (19/12/2026, écrite avant toute mesure du SVM
  réduit)** : entre « réduit + class_weight » et « réduit + prototypes », on retient celle qui a le meilleur rappel
  scratches moyen sur la validation (3 graines de `reduction.GRAINES`, mêmes 15 images que pour YOLO). L'écart
  entre les deux est comparé à l'écart-type (ddof=1) de leur différence appariée, graine par graine (même graine =
  mêmes 15 images) : s'il est inférieur, on garde la plus simple, class_weight (une option du SVM retenu, au lieu
  d'un second classifieur). Réglages fixés (texture, C = 10, gamma = 1 / dimension, ceux du SVM complet), sans
  nouvelle grille, pour que la perte mesure la réduction seule.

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
| 17/12/2026 | Adem | P1 tôles | SVM RBF, descripteurs texture (40 valeurs) | Réf. | complet | 0 (`REF_GRAINE`) | StandardScaler + SVC RBF ; grille C [0.1, 1, 10, 100, 1000] × gamma [0.1, 0.3, 1, 3, 10] / dimension ; meilleur : C = 10, gamma = 1 / dim | accuracy (classification, 120 images) | 0.992 | — | — | p1-svm | **oui** | min de la grille 0.817 ; égalité départagée par le modèle le plus simple (moins de descripteurs, C puis gamma plus petits), règle écrite avant la grille ; rappel par classe : crazing 1.000, inclusion 1.000, patches 1.000, pitted_surface 1.000, rolled-in_scale 1.000, scratches 0.950 (1 scratches prise pour inclusion) |
| 17/12/2026 | Adem | P1 tôles | SVM RBF, descripteurs hog (1764 valeurs) | Réf. | complet | 0 (`REF_GRAINE`) | StandardScaler + SVC RBF ; grille C [0.1, 1, 10, 100, 1000] × gamma [0.1, 0.3, 1, 3, 10] / dimension ; meilleur : C = 10, gamma = 1 / dim | accuracy (classification, 120 images) | 0.917 | — | — | p1-svm | non | min de la grille 0.325 ; égalité départagée par le modèle le plus simple (moins de descripteurs, C puis gamma plus petits), règle écrite avant la grille |
| 17/12/2026 | Adem | P1 tôles | SVM RBF, descripteurs hog+texture (1804 valeurs) | Réf. | complet | 0 (`REF_GRAINE`) | StandardScaler + SVC RBF ; grille C [0.1, 1, 10, 100, 1000] × gamma [0.1, 0.3, 1, 3, 10] / dimension ; meilleur : C = 10, gamma = 0.3 / dim | accuracy (classification, 120 images) | 0.967 | — | — | p1-svm | non | min de la grille 0.342 ; égalité départagée par le modèle le plus simple (moins de descripteurs, C puis gamma plus petits), règle écrite avant la grille |
| 17/12/2026 | Adem | P1 tôles | Localisation classique (écart au fond flouté, TD 2 étape 11) | Réf. | complet | — | grille du TD 2 (sigma 5/10/25, k 1.5-3.0, aire 50/150/400, 36 réglages) ; meilleur : sigma 5, k 2.0, aire 400 px | F1 sans la classe, IoU 0.5 | 0.214 | — | — | p1-svm | non : optimum au bord (sigma 5, aire 400) → grille élargie | précision 0.217, rappel 0.212 |
| 17/12/2026 | Adem | P1 tôles | Localisation classique (écart au fond flouté, TD 2 étape 11) | Réf. | complet | — | grille élargie 1 (+ sigma 3, + aires 800/1600, 80 réglages) ; meilleur : sigma 25, k 1.5, aire 800 px | F1 sans la classe, IoU 0.5 | 0.217 | — | — | p1-svm | non : optimum au bord (sigma 25, k 1.5) → grille élargie | précision 0.260, rappel 0.186 ; surface très plate (0.20 à 0.217 sur une large zone) |
| 17/12/2026 | Adem | P1 tôles | Localisation classique (écart au fond flouté, TD 2 étape 11) | Réf. | complet | — | grille élargie 2 (+ sigma 50, + k 1.0, 125 réglages) ; meilleur : sigma 25, k 1.5, aire 800 px | F1 sans la classe, IoU 0.5 | 0.217 | — | — | p1-svm | **oui** (optimum à l'intérieur de la grille) | précision 0.260, rappel 0.186 ; surface très plate (0.20 à 0.217 sur une large zone) |
| 17/12/2026 | Adem | P1 tôles | YOLOv8n `yolo_complet.pt`, seuil de confiance | DL | complet | 0 | 416 px, NMS agnostique ; seuils 0.05 à 0.95 par pas de 0.05 | F1 sans la classe, IoU 0.5 | 0.706 | — | conf 0.45 | p1-svm | **oui** (pour la comparaison ; seuil par les coûts dans #7) | précision 0.808, rappel 0.628 |
| 17/12/2026 | Adem | P1 tôles | **Comparaison** : référence (SVM texture + localisation classique) | Réf. | complet | — | réglages retenus ci-dessus | F1 classe exigée, IoU 0.5 | 0.213 | — | — | p1-svm | — | classe exigée IoU 0.5 : P 0.255 / R 0.182 / F1 0.213 ; sans la classe IoU 0.5 : P 0.260 / R 0.186 / F1 0.217 ; sans la classe IoU 0.3 : P 0.531 / R 0.380 / F1 0.443 |
| 17/12/2026 | Adem | P1 tôles | **Comparaison** : YOLO (`yolo_complet.pt`, conf 0.45) | DL | complet | — | réglages retenus ci-dessus | F1 classe exigée, IoU 0.5 | 0.706 | — | — | p1-svm | — | classe exigée IoU 0.5 : P 0.808 / R 0.628 / F1 0.706 ; sans la classe IoU 0.5 : P 0.808 / R 0.628 / F1 0.706 ; sans la classe IoU 0.3 : P 0.883 / R 0.686 / F1 0.772. Par classe (F1, classe exigée, IoU 0.5) : crazing : réf. F1 0.000, YOLO 0.358; inclusion : réf. F1 0.146, YOLO 0.732; patches : réf. F1 0.189, YOLO 0.926; pitted_surface : réf. F1 0.484, YOLO 0.840; rolled-in_scale : réf. F1 0.129, YOLO 0.486; scratches : réf. F1 0.491, YOLO 0.789 |
| 18/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, max_samples 2048 (#14) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 200 €), 16 expériences | 2 / 16 anomalies manquées, 20 fausses alertes (6,9 / h), délai médian 57,5 s (max 311 s) | 24 000 € | score >= 0,5652, k = 1 | p3-couts | non, remplacée le 19/12 | règle et coûts revus après la relecture de la PR #36 |
| 18/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 32 s (#15) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 200 €), 16 expériences | 3 / 16 anomalies manquées, 14 fausses alertes (4,8 / h), délai médian 81 s (max 317 s) | 32 800 € | score >= 0,1989, k = 20 | p3-couts | non | plus cher que la référence ; même choix pour les rapports 10, 50 et 200 |
| 18/12/2026 | Jawad | Pompes | Autoencodeur Conv1D, **3 graines** | DL | entraînement = normal (anomaly-free + 2 débuts) | 0, 1, 2 | recalage 30 s, fenêtre 32 s, 30 époques (#15) | AP fenêtres, mêmes instants (hasard 0,372) | 0,642 ± 0,004 (0,644, 0,637, 0,645) | 32 800 € / 43 400 € / 42 200 € | — | p3-couts | — | à égalité avec la référence (0,649) en AP ; plus cher qu'elle en coût pour les 3 graines |
| 19/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 30 s, max_samples 2048 (#14) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 300 €), alerte jusqu'à 10 s avant l'anomalie = détection, 16 expériences | 1 / 16 anomalies manquées (valve1_03), 20 fausses alertes (6,9 / h), délai médian 56 s (max 311 s) | 16 000 € | score >= 0,5617, k = 1 | p3-couts | **oui** | modèle du pipeline ; même choix pour les rapports de coût 10, 50 et 200 |
| 19/12/2026 | Jawad | Pompes | Isolation Forest | Réf. | entraînement = normal (anomaly-free + 2 débuts) | 0 | idem ; fenêtre d'avance de 60 s au lieu de 10 s | coût par événement (panne non vue 10 000 €, intervention inutile 300 €), alerte jusqu'à 60 s avant l'anomalie = détection, 16 expériences | 0 / 16 anomalies manquées, 24 fausses alertes (8,3 / h), délai médian -12 s, 9 anomalies « vues » en avance | 7 200 € | score >= 0,5274, k = 3 | p3-couts | non | avances dues au hasard, voir note (b) |
| 19/12/2026 | Jawad | Pompes | Autoencodeur Conv1D | DL | entraînement = normal (anomaly-free + 2 débuts) | 0 | recalage 30 s, fenêtre 32 s (#15) ; règle k fenêtres consécutives, k dans {1, 3, 5, 10, 20} | coût par événement (panne non vue 10 000 €, intervention inutile 300 €), alerte jusqu'à 10 s avant l'anomalie = détection, 16 expériences | 3 / 16 anomalies manquées, 13 fausses alertes (4,5 / h), délai médian 62 s (max 243 s) | 33 900 € | score >= 0,2040, k = 3 | p3-couts | non | plus cher que la référence ; même choix pour les rapports 10, 50 et 200 |
| 19/12/2026 | Jawad | Pompes | Autoencodeur Conv1D, **3 graines** | DL | entraînement = normal (anomaly-free + 2 débuts) | 0, 1, 2 | recalage 30 s, fenêtre 32 s, 30 époques (#15) | AP fenêtres, mêmes instants (hasard 0,372) ; coût comme ci-dessus | 0,642 ± 0,004 (0,644, 0,637, 0,645) | 33 900 € / 35 400 € / 33 300 € | — | p3-couts | — | à égalité avec la référence (0,649) en AP ; plus cher qu'elle en coût pour les 3 graines |
| 19/12/2026 | Adem | P1 tôles | YOLOv8n `yolo_complet.pt`, seuil au coût minimal | DL | complet | 0 | 416 px, NMS agnostique, conf ≥ 0.01 ; balayage de 2154 seuils (tous les scores observés) ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total (120 tôles) | 600 € | 5.00 €/tôle | 0.233 | p1-evaluation | **oui** (seuil propre à ce modèle) | manquées 0, confusions 2 (règle « tout type présent » : 1), fausses zones 100 ; 5.00 €/tôle. Au seuil du F1 maximal (0.45) : 4730 € (manquées 9). Classification par tôle (boîte au score le plus haut) : accuracy 0.983 (tout type présent : 0.992) ; rappel par classe : crazing 1.000, inclusion 0.950, patches 1.000, pitted_surface 0.950, rolled-in_scale 1.000, scratches 1.000 |
| 19/12/2026 | Adem | P1 tôles | YOLOv8n `yolo_complet_g1.pt`, seuil au coût minimal | DL | complet | 1 | 416 px, NMS agnostique, conf ≥ 0.01 ; balayage de 1847 seuils (tous les scores observés) ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total (120 tôles) | 700 € | 5.83 €/tôle | 0.247 | p1-evaluation | **oui** (seuil propre à ce modèle) | manquées 0, confusions 4 (règle « tout type présent » : 2), fausses zones 100 ; 5.83 €/tôle. Au seuil du F1 maximal (0.45) : 8335 € (manquées 16). Classification par tôle (boîte au score le plus haut) : accuracy 0.967 (tout type présent : 0.983) ; rappel par classe : crazing 1.000, inclusion 0.900, patches 0.950, pitted_surface 0.950, rolled-in_scale 1.000, scratches 1.000 |
| 19/12/2026 | Adem | P1 tôles | YOLOv8n `yolo_complet_g2.pt`, seuil au coût minimal | DL | complet | 2 | 416 px, NMS agnostique, conf ≥ 0.01 ; balayage de 2486 seuils (tous les scores observés) ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total (120 tôles) | 970 € | 8.08 €/tôle | 0.181 | p1-evaluation | **oui** (seuil propre à ce modèle) | manquées 0, confusions 5 (règle « tout type présent » : 4), fausses zones 144 ; 8.08 €/tôle. Au seuil du F1 maximal (0.45) : 8375 € (manquées 16). Classification par tôle (boîte au score le plus haut) : accuracy 0.958 (tout type présent : 0.967) ; rappel par classe : crazing 1.000, inclusion 0.900, patches 1.000, pitted_surface 0.850, rolled-in_scale 1.000, scratches 1.000 |
| 19/12/2026 | Adem | P1 tôles | **Synthèse** YOLO, seuil au coût minimal, graines 0, 1, 2 | DL | complet | 0, 1, 2 | seuils 0.233 / 0.247 / 0.181 ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total moyen ± écart-type (ddof=1) | 756.7 ± 191.4 € | 6.31 ± 1.59 €/tôle | — | p1-evaluation | mesure de référence | coûts 600 / 700 / 970 € ; manquées 0.0 ± 0.0, confusions 3.7 ± 1.5, fausses zones 114.7 ± 25.4 ; accuracy par tôle 0.969 ± 0.013 |
| 19/12/2026 | Adem | P1 tôles | Référence (SVM texture + localisation classique), même barème | Réf. | complet | 0 (`REF_GRAINE`) | réglages retenus de reference_svm.json ; pas de score : un seul point de fonctionnement ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total (120 tôles) | 1775 € | 14.79 €/tôle | — | p1-evaluation | — | manquées 2, confusions 1 (règle « tout type présent » : 1), fausses zones 145 ; 14.79 €/tôle. SVM seul : accuracy 0.992 (tout type présent : 0.992) |
| 19/12/2026 | Adem | P1 tôles | Hybride : boîtes de `yolo_complet.pt`, type de la tôle par le SVM retenu | DL + Réf. | complet | 0 | aucun entraînement ; seuil rechoisi au coût minimal (2154 seuils) ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total (120 tôles) | 550 € | 4.58 €/tôle | 0.233 | p1-evaluation | **configuration ajoutée APRÈS avoir vu les résultats de validation** (le SVM nomme mieux le défaut) ; à figer dans test_final.py avant le test | manquées 0, confusions 1, fausses zones 100 ; YOLO seul au même modèle : 600 € (2 confusions) |
| 19/12/2026 | Adem | P1 tôles | Hybride : boîtes de `yolo_complet_g1.pt`, type de la tôle par le SVM retenu | DL + Réf. | complet | 1 | aucun entraînement ; seuil rechoisi au coût minimal (1847 seuils) ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total (120 tôles) | 550 € | 4.58 €/tôle | 0.247 | p1-evaluation | **configuration ajoutée APRÈS avoir vu les résultats de validation** (le SVM nomme mieux le défaut) ; à figer dans test_final.py avant le test | manquées 0, confusions 1, fausses zones 100 ; YOLO seul au même modèle : 700 € (4 confusions) |
| 19/12/2026 | Adem | P1 tôles | Hybride : boîtes de `yolo_complet_g2.pt`, type de la tôle par le SVM retenu | DL + Réf. | complet | 2 | aucun entraînement ; seuil rechoisi au coût minimal (2486 seuils) ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total (120 tôles) | 770 € | 6.42 €/tôle | 0.181 | p1-evaluation | **configuration ajoutée APRÈS avoir vu les résultats de validation** (le SVM nomme mieux le défaut) ; à figer dans test_final.py avant le test | manquées 0, confusions 1, fausses zones 144 ; YOLO seul au même modèle : 970 € (5 confusions) |
| 19/12/2026 | Adem | P1 tôles | **Synthèse** hybride, graines 0, 1, 2 | DL + Réf. | complet | 0, 1, 2 | seuils 0.233 / 0.247 / 0.181 ; coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), passés en paramètres (PR #38) | coût total moyen ± écart-type (ddof=1) | 623.3 ± 127.0 € | 5.19 ± 1.06 €/tôle | — | p1-evaluation | **configuration ajoutée APRÈS avoir vu les résultats de validation** (le SVM nomme mieux le défaut) ; à figer dans test_final.py avant le test | coûts 550 / 550 / 770 € contre YOLO seul 600 / 700 / 970 € : gain 50 / 150 / 200 € par graine (moyenne 133 €), qui vient des confusions (YOLO 2 / 4 / 5, hybride 1 / 1 / 1) |
| 19/12/2026 | Adem | P1 tôles | **Sensibilité aux coûts** (YOLO, hybride, référence) | DL / Réf. | complet | 0, 1, 2 | fausse zone 2 / 5 / 20 € (défaut 500), défaut livré 200 / 2000 € (zone 5), confusion 50 ; seuils rechoisis à chaque fois | classement des coûts moyens | hybride < YOLO < référence | — | — | p1-evaluation | classement inchangé dans les 5 cas | défaut 500 / zone 2 € : YOLO 413, hybride 279, réf. 1340 €, seuils YOLO 0.233 / 0.247 / 0.181; défaut 500 / zone 5 € : YOLO 757, hybride 623, réf. 1775 €, seuils YOLO 0.233 / 0.247 / 0.181; défaut 500 / zone 20 € : YOLO 2123, hybride 1990, réf. 3950 €, seuils YOLO 0.233 / 0.247 / 0.279; défaut 200 / zone 5 € : YOLO 693, hybride 560, réf. 1175 €, seuils YOLO 0.233 / 0.247 / 0.279; défaut 2000 / zone 5 € : YOLO 757, hybride 623, réf. 4775 €, seuils YOLO 0.233 / 0.247 / 0.181 |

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

## Notes sur la référence sans deep learning des tôles (17/12/2026)

Recalcul depuis le dépôt (descripteurs et grilles dans `projet/cache/`, quelques secondes) ; `--reregler` refait
les grilles (environ 25 s) :

```
uv run python -m projet.toles.reference_svm
```

- (a) Classification : le SVM sur la texture seule (LBP + GLCM, 40 valeurs) fait 0.992 sur la validation (une
  erreur sur 120 images). Le HOG seul fait 0.917, et l'ajouter à la texture fait baisser (0.967) : ses 1764
  valeurs dominent la distance du noyau RBF. Les défauts NEU se distinguent par leur texture plus que par leurs
  contours, sur ce jeu. Avec 120 images, une erreur vaut 0,8 point : 0.992 et 0.983 ne se distinguent pas.
  Le 0.992 est le meilleur de 75 configurations (3 jeux de descripteurs × 25 couples C / gamma) mesurées sur les
  mêmes 120 images de validation : il est donc optimiste. Le test final donnera la vraie valeur.
- (b) Localisation : la référence est limitée par sa géométrie, pas par sa classe. Sans tenir compte de la classe,
  F1 0.217 (IoU 0.5) contre 0.706 pour YOLO ; avec la classe exigée, 0.213 contre 0.706. La grille du TD a été
  élargie deux fois parce que l'optimum tombait au bord ; le F1 reste entre 0.20 et 0.217 sur une large zone : c'est
  la méthode qui plafonne, pas son réglage.
- (c) À IoU 0.3, la référence monte à 0.443 (contre 0.772), avec 104 vrais positifs au lieu de 51 : une bonne
  part de ses boîtes touchent le défaut sans l'encadrer assez précisément pour IoU 0.5 (à vérifier sur les images
  dans l'analyse des erreurs, #22). Les réglages ont été choisis à IoU 0.5 et non refaits à 0.3.
- (d) Par classe (F1, classe exigée, IoU 0.5), YOLO l'emporte partout ; la référence ne trouve aucun crazing
  (0 sur 44) et reste sous 0.2 pour inclusion, patches et rolled-in_scale. Ses meilleures classes sont scratches
  (0.491) et pitted_surface (0.484).
- (e) La référence n'a pas de score de confiance : ni courbe précision / rappel, ni mAP. La comparaison se fait donc
  en précision / rappel / F1 à un seuil, le même critère pour les deux méthodes.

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

## Notes sur l'évaluation des tôles par les coûts (19/12/2026)

Coûts 500 / 5 / 50 € (défaut livré / fausse zone / confusion), d'abord passés en paramètres en attendant la PR #38,
puis lus dans config.py après sa fusion : mêmes seuils et mêmes coûts, toles_evaluation.json inchangé.
`uv run python -m projet.toles.evaluation` refait tout sur la validation en 110 s (mesuré le 19/12/2026, CPU
i7-14650HX, `uv run` compris ; le module affiche 73 s de calcul).

- (a) Au coût minimal, YOLO ne laisse passer aucune tôle de validation (0 manquée sur 120, pour les 3 graines),
  avec un seuil bas (0.181 à 0.247) : un défaut livré coûte autant que 100 fausses zones. Son coût vient surtout des
  fausses zones : 100 × 5 = 500 € sur les 600 € de `yolo_complet`.
- (b) Au seuil du F1 maximal (0.45, celui de reference_svm), `yolo_complet` laisserait passer 9 tôles et coûterait
  4730 € au lieu de 600 € (8335 et 8375 € pour les graines 1 et 2, 16 tôles manquées chacune). Le seuil choisi par
  les coûts change donc nettement la décision.
- (c) Coût moyen de YOLO sur 3 graines : 756.7 ± 191.4 € (6.31 ± 1.59 €/tôle), contre 1775 € (14.79 €/tôle) pour la
  référence, qui laisse passer 2 tôles (1000 €) et produit 145 fausses zones (725 €).
- (d) Pour nommer le défaut d'une tôle, le SVM (0.992) fait au moins aussi bien que YOLO (0.969 ± 0.013, classe de
  la boîte au score le plus haut). L'apport de YOLO est dans la localisation, pas dans le type.
- (e) 7 tôles de validation sur 120 (73 sur 1080 en entraînement) portent des défauts de deux types (souvent une
  inclusion en plus) : patches_188, patches_249, pitted_surface_261, scratches_118, scratches_210, scratches_229,
  scratches_230. L'hypothèse « un seul type par tôle » est donc fausse dans 6 % des cas. Avec la règle « tout type
  présent », les confusions de YOLO au seuil retenu passent de 2 / 4 / 5 à 1 / 2 / 4 ; celle du SVM reste à 1.
- (f) Limite majeure : NEU-DET n'a aucune tôle saine. Les fausses alertes sur tôle saine, majoritaires sur une vraie
  ligne, ne sont pas mesurées ; avec un seuil aussi bas, elles seraient sans doute nombreuses. Une tôle dont toutes
  les boîtes tombent à côté du défaut compte comme signalée (pas comme manquée), avec ses fausses zones.
- (g) Le seuil est choisi et mesuré sur les mêmes 120 tôles : ces coûts sont optimistes ; la mesure non biaisée est
  celle du test final (evaluer_test, sans réglage).
- (h) Le seuil retenu se cale juste sous le meilleur score de la tôle la plus difficile de la validation
  (rolled-in_scale_226 pour la graine 0 : 0.2343 ; crazing_229 : 0.2466 ; crazing_36 : 0.1825) : c'est le seuil le
  plus haut qui ne laisse passer aucune tôle. Il dépend donc d'une seule image, et une tôle de test plus difficile
  serait manquée. C'est aussi pourquoi il bouge peu avec les coûts (sensibilité ci-dessous).

## Notes sur la sensibilité aux coûts et le système hybride (19/12/2026)

- (a) Sensibilité : seuils rechoisis sur la validation pour une fausse zone à 2, 5 et 20 € (défaut livré 500) puis
  un défaut livré à 200 et 2000 € (fausse zone 5). Le classement hybride < YOLO < référence ne change dans aucun
  des 5 cas. Les seuils de YOLO restent 0.233 / 0.247 / 0.181, sauf pour la graine 2 quand une fausse zone coûte
  20 € ou un défaut livré 200 € (0.279, une tôle alors laissée passer). Avec un défaut à 2000 €, le coût de YOLO ne
  change pas (aucune tôle manquée) et celui de la référence monte à 4775 € (ses 2 tôles manquées).
- (b) Hybride (boîtes et seuil de YOLO, type par le SVM) : **configuration ajoutée après avoir vu les résultats de
  validation**, à figer dans test_final.py avant le test (option `hybride=True` de evaluer_test). Aucun
  entraînement. Coût 623.3 ± 127.0 € contre 756.7 ± 191.4 € pour YOLO seul : gain de 50 / 150 / 200 € selon la
  graine, qui vient uniquement des confusions (YOLO 2 / 4 / 5, hybride 1 / 1 / 1 : l'erreur du SVM). Le gain est de
  même signe aux 3 graines, mais plus petit que l'écart entre graines de YOLO, et il a été vu sur la même
  validation que celle qui l'a suggéré : à confirmer sur le test.
