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
- **Défauts rares, choix de la solution (19/12/2026, écrite après les 9 entraînements et avant la comparaison des
  solutions (Ultralytics choisit best.pt sur la validation et affiche le mAP global pendant l'entraînement))** :
  solution retenue = meilleure AP scratches moyenne (3 graines, validation). Si l'écart avec la
  suivante est inférieur à un écart-type, on retient la plus simple dans l'ordre surech < augm < copypaste.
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
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution surech (suréchantillonnage) | DL | scratches réduit à 15 images d'entraînement + surech (288 boîtes scratches en entraînement) | 0 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1434 s ; poids `scratches15_surech_g0.pt` | AP@0.5 scratches | 0.768 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.754 ; AP@0.5 par classe : crazing 0.560, inclusion 0.770, patches 0.955, pitted_surface 0.840, rolled-in_scale 0.634, scratches 0.768 ; mAP@0.5:0.95 = 0.412. Gain scratches face à la base de même graine : +0.028 ; perte face au complet : +0.124 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution surech (suréchantillonnage) | DL | scratches réduit à 15 images d'entraînement + surech (312 boîtes scratches en entraînement) | 1 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1389 s ; poids `scratches15_surech_g1.pt` | AP@0.5 scratches | 0.761 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.748 ; AP@0.5 par classe : crazing 0.526, inclusion 0.756, patches 0.951, pitted_surface 0.884, rolled-in_scale 0.610, scratches 0.761 ; mAP@0.5:0.95 = 0.424. Gain scratches face à la base de même graine : +0.048 ; perte face au complet : +0.144 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution surech (suréchantillonnage) | DL | scratches réduit à 15 images d'entraînement + surech (300 boîtes scratches en entraînement) | 2 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1334 s ; poids `scratches15_surech_g2.pt` | AP@0.5 scratches | 0.750 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.731 ; AP@0.5 par classe : crazing 0.501, inclusion 0.749, patches 0.915, pitted_surface 0.835, rolled-in_scale 0.632, scratches 0.750 ; mAP@0.5:0.95 = 0.426. Gain scratches face à la base de même graine : +0.040 ; perte face au complet : +0.127 |
| 19/12/2026 | Adem | P2 rares | **Synthèse** solution surech, graines 0, 1, 2 | DL | scratches 15 + surech | 0, 1, 2 | imgsz 416, 100 epochs | AP@0.5 scratches, moyenne ± écart-type (ddof=1) | 0.760 ± 0.009 | — | — | p1-rares-solutions | **oui** (règle : égalité avec augm dans le bruit, la plus simple) | gain face à la base +0.028 / +0.048 / +0.040 -> 0.039 ± 0.010, soit 23% de la perte de la base (0.171) regagnée ; mAP@0.5 0.744 ± 0.012 (écart à la base 0.011 ± 0.024) ; boîtes scratches en entraînement 288 / 312 / 300 ; écart à la base des autres classes : crazing 0.052 ± 0.117, inclusion -0.003 ± 0.025, patches 0.004 ± 0.026, pitted_surface -0.032 ± 0.025, rolled-in_scale 0.005 ± 0.024 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution augm (augmentation ciblée) | DL | scratches réduit à 15 images d'entraînement + augm (288 boîtes scratches en entraînement) | 0 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1289 s ; poids `scratches15_augm_g0.pt` | AP@0.5 scratches | 0.757 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.744 ; AP@0.5 par classe : crazing 0.540, inclusion 0.782, patches 0.955, pitted_surface 0.826, rolled-in_scale 0.602, scratches 0.757 ; mAP@0.5:0.95 = 0.426. Gain scratches face à la base de même graine : +0.018 ; perte face au complet : +0.135 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution augm (augmentation ciblée) | DL | scratches réduit à 15 images d'entraînement + augm (312 boîtes scratches en entraînement) | 1 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1311 s ; poids `scratches15_augm_g1.pt` | AP@0.5 scratches | 0.766 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.733 ; AP@0.5 par classe : crazing 0.460, inclusion 0.753, patches 0.960, pitted_surface 0.864, rolled-in_scale 0.592, scratches 0.766 ; mAP@0.5:0.95 = 0.428. Gain scratches face à la base de même graine : +0.053 ; perte face au complet : +0.139 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution augm (augmentation ciblée) | DL | scratches réduit à 15 images d'entraînement + augm (300 boîtes scratches en entraînement) | 2 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1315 s ; poids `scratches15_augm_g2.pt` | AP@0.5 scratches | 0.786 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.746 ; AP@0.5 par classe : crazing 0.524, inclusion 0.751, patches 0.951, pitted_surface 0.887, rolled-in_scale 0.579, scratches 0.786 ; mAP@0.5:0.95 = 0.425. Gain scratches face à la base de même graine : +0.075 ; perte face au complet : +0.091 |
| 19/12/2026 | Adem | P2 rares | **Synthèse** solution augm, graines 0, 1, 2 | DL | scratches 15 + augm | 0, 1, 2 | imgsz 416, 100 epochs | AP@0.5 scratches, moyenne ± écart-type (ddof=1) | 0.770 ± 0.015 | — | — | p1-rares-solutions | non (égalité avec surech dans le bruit ; surech est plus simple) | gain face à la base +0.018 / +0.053 / +0.075 -> 0.049 ± 0.029, soit 29% de la perte de la base (0.171) regagnée ; mAP@0.5 0.741 ± 0.007 (écart à la base 0.007 ± 0.011) ; boîtes scratches en entraînement 288 / 312 / 300 ; écart à la base des autres classes : crazing 0.031 ± 0.087, inclusion 0.001 ± 0.032, patches 0.019 ± 0.007, pitted_surface -0.027 ± 0.038, rolled-in_scale -0.029 ± 0.025 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution copypaste (copy-paste) | DL | scratches réduit à 15 images d'entraînement + copypaste (189 boîtes scratches en entraînement) | 0 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1318 s ; poids `scratches15_copypaste_g0.pt` | AP@0.5 scratches | 0.644 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.722 ; AP@0.5 par classe : crazing 0.553, inclusion 0.794, patches 0.960, pitted_surface 0.801, rolled-in_scale 0.582, scratches 0.644 ; mAP@0.5:0.95 = 0.405. Gain scratches face à la base de même graine : -0.095 ; perte face au complet : +0.248 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution copypaste (copy-paste) | DL | scratches réduit à 15 images d'entraînement + copypaste (191 boîtes scratches en entraînement) | 1 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1319 s ; poids `scratches15_copypaste_g1.pt` | AP@0.5 scratches | 0.607 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.713 ; AP@0.5 par classe : crazing 0.571, inclusion 0.751, patches 0.915, pitted_surface 0.855, rolled-in_scale 0.579, scratches 0.607 ; mAP@0.5:0.95 = 0.391. Gain scratches face à la base de même graine : -0.107 ; perte face au complet : +0.299 |
| 19/12/2026 | Adem | P2 rares | YOLOv8n (COCO → NEU), réglage A, solution copypaste (copy-paste) | DL | scratches réduit à 15 images d'entraînement + copypaste (190 boîtes scratches en entraînement) | 2 | imgsz 416, 100 epochs, batch 16, amp off, GPU RTX 4070 ; 1324 s ; poids `scratches15_copypaste_g2.pt` | AP@0.5 scratches | 0.465 | — | — | p1-rares-solutions | voir synthèse | mAP@0.5 = 0.682 ; AP@0.5 par classe : crazing 0.495, inclusion 0.762, patches 0.892, pitted_surface 0.820, rolled-in_scale 0.660, scratches 0.465 ; mAP@0.5:0.95 = 0.396. Gain scratches face à la base de même graine : -0.245 ; perte face au complet : +0.412 |
| 19/12/2026 | Adem | P2 rares | **Synthèse** solution copypaste, graines 0, 1, 2 | DL | scratches 15 + copypaste | 0, 1, 2 | imgsz 416, 100 epochs | AP@0.5 scratches, moyenne ± écart-type (ddof=1) | 0.572 ± 0.094 | — | — | p1-rares-solutions | non (pire que la base réduite) | gain face à la base -0.095 / -0.107 / -0.245 -> -0.149 ± 0.084, soit -87% de la perte de la base (0.171) regagnée ; mAP@0.5 0.706 ± 0.021 (écart à la base -0.028 ± 0.033) ; boîtes scratches en entraînement 189 / 191 / 190 ; écart à la base des autres classes : crazing 0.062 ± 0.131, inclusion 0.008 ± 0.039, patches -0.014 ± 0.039, pitted_surface -0.060 ± 0.029, rolled-in_scale -0.014 ± 0.039 |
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
| 19/12/2026 | Adem | P2 rares | SVM RBF texture, complet | Réf. | complet | 0, 1, 2 | texture (LBP + GLCM, 40 valeurs), StandardScaler + SVC RBF, C = 10, gamma = 1 / dim (réglage du SVM complet, fixé) ; ne dépend pas de la graine | rappel scratches (classification, 120 images), moyenne ± écart-type (ddof=1) ; accuracy | 0.950 ± 0.000 ; accuracy 0.992 ± 0.000 | — | — | p1-rares-svm | référence du mode réduit | par graine : rappel scratches 0.950 / 0.950 / 0.950, accuracy 0.992 / 0.992 / 0.992 ; rappel des autres classes : crazing 1.000 ± 0.000, inclusion 1.000 ± 0.000, patches 1.000 ± 0.000, pitted_surface 1.000 ± 0.000, rolled-in_scale 1.000 ± 0.000 ; écart-type 0 : même modèle aux 3 graines, toute la variabilité de la perte vient du réduit |
| 19/12/2026 | Adem | P2 rares | SVM RBF texture, réduit | Réf. | scratches réduit à 15 images d'entraînement | 0, 1, 2 | texture (LBP + GLCM, 40 valeurs), StandardScaler + SVC RBF, C = 10, gamma = 1 / dim (réglage du SVM complet, fixé) | rappel scratches (classification, 120 images), moyenne ± écart-type (ddof=1) ; accuracy | 0.650 ± 0.000 ; accuracy 0.942 ± 0.000 | — | — | p1-rares-svm | mesure de la perte | par graine : rappel scratches 0.650 / 0.650 / 0.650, accuracy 0.942 / 0.942 / 0.942 ; rappel des autres classes : crazing 1.000 ± 0.000, inclusion 1.000 ± 0.000, patches 1.000 ± 0.000, pitted_surface 1.000 ± 0.000, rolled-in_scale 1.000 ± 0.000 ; perte complet - réduit : rappel scratches 0.300 ± 0.000, accuracy 0.050 ± 0.000 ; scratches prises pour inclusion (21 sur 60 sur les 3 graines) |
| 19/12/2026 | Adem | P2 rares | SVM RBF texture, réduit + class_weight | Réf. | scratches 15 | 0, 1, 2 | texture (LBP + GLCM, 40 valeurs), StandardScaler + SVC RBF, C = 10, gamma = 1 / dim (réglage du SVM complet, fixé), class_weight="balanced" (poids 915 / (6 × 15) = 10.17 pour scratches, 915 / (6 × 180) = 0.847 pour les autres classes, soit 12 fois plus) | rappel scratches (classification, 120 images), moyenne ± écart-type (ddof=1) ; accuracy | 0.867 ± 0.104 ; accuracy 0.978 ± 0.017 | — | — | p1-rares-svm | **oui** (règle du journal) | par graine : rappel scratches 0.900 / 0.950 / 0.750, accuracy 0.983 / 0.992 / 0.958 ; rappel des autres classes : crazing 1.000 ± 0.000, inclusion 1.000 ± 0.000, patches 1.000 ± 0.000, pitted_surface 1.000 ± 0.000, rolled-in_scale 1.000 ± 0.000 ; gain face au réduit (rappel scratches) +0.250 / +0.300 / +0.100 -> 0.217 ± 0.104, soit 72% de la perte regagnée |
| 19/12/2026 | Adem | P2 rares | Prototypes (centroïde le plus proche), réduit | Réf. | scratches 15 | 0, 1, 2 | texture standardisée (scaler de l'entraînement réduit), NearestCentroid, 6 classes | rappel scratches (classification, 120 images), moyenne ± écart-type (ddof=1) ; accuracy | 0.450 ± 0.000 ; accuracy 0.819 ± 0.005 | — | — | p1-rares-svm | non (règle du journal) | par graine : rappel scratches 0.450 / 0.450 / 0.450, accuracy 0.817 / 0.817 / 0.825 ; rappel des autres classes : crazing 0.900 ± 0.000, inclusion 0.817 ± 0.029, patches 0.950 ± 0.000, pitted_surface 0.800 ± 0.000, rolled-in_scale 1.000 ± 0.000 ; gain face au réduit (rappel scratches) -0.200 / -0.200 / -0.200 -> -0.200 ± 0.000, soit -67% de la perte regagnée |
| 19/12/2026 | Adem | P2 rares | **Choix** de la référence en mode réduit | Réf. | scratches 15 | 0, 1, 2 | règle fixée avant les mesures (différence appariée) | rappel scratches, class_weight - prototypes | +0.417 (par graine +0.450 / +0.500 / +0.300) | — | — | p1-rares-svm | **class_weight** | écart 0.417 > écart-type de la différence appariée 0.104 : class_weight est meilleure hors du bruit (et c'est aussi la plus simple) |
| 19/12/2026 | Adem | P2 rares | YOLO complet (yolo_complet, _g1, _g2), classification par tôle | DL | complet | 0, 1, 2 | classe de la boîte au meilleur score, conf ≥ 0.01, 416 px, NMS agnostique (evaluation.classes_par_tole), CPU | rappel scratches (classification, mêmes 120 images que le SVM) ; accuracy | 1.000 ± 0.000 ; accuracy 0.969 ± 0.013 | — | — | p1-rares-svm | même métrique que le SVM (règle 5) | par graine : rappel scratches 1.000 / 1.000 / 1.000, accuracy 0.983 / 0.967 / 0.958 ; rappel des autres classes : crazing 1.000 ± 0.000, inclusion 0.917 ± 0.029, patches 0.983 ± 0.029, pitted_surface 0.917 ± 0.058, rolled-in_scale 1.000 ± 0.000 |
| 19/12/2026 | Adem | P2 rares | YOLO réduit, base (scratches15_base_g*), classification par tôle | DL | scratches 15 | 0, 1, 2 | classe de la boîte au meilleur score, conf ≥ 0.01, 416 px, NMS agnostique (evaluation.classes_par_tole), CPU | rappel scratches (classification, mêmes 120 images que le SVM) ; accuracy | 1.000 ± 0.000 ; accuracy 0.978 ± 0.005 | — | — | p1-rares-svm | même métrique que le SVM (règle 5) | par graine : rappel scratches 1.000 / 1.000 / 1.000, accuracy 0.983 / 0.975 / 0.975 ; rappel des autres classes : crazing 1.000 ± 0.000, inclusion 0.900 ± 0.000, patches 1.000 ± 0.000, pitted_surface 0.967 ± 0.029, rolled-in_scale 1.000 ± 0.000 |
| 19/12/2026 | Adem | P2 rares | YOLO réduit + surech (scratches15_surech_g*), classification par tôle | DL | scratches 15 + surech | 0, 1, 2 | classe de la boîte au meilleur score, conf ≥ 0.01, 416 px, NMS agnostique (evaluation.classes_par_tole), CPU | rappel scratches (classification, mêmes 120 images que le SVM) ; accuracy | 0.983 ± 0.029 ; accuracy 0.969 ± 0.005 | — | — | p1-rares-svm | même métrique que le SVM (règle 5) | par graine : rappel scratches 1.000 / 1.000 / 0.950, accuracy 0.975 / 0.967 / 0.967 ; rappel des autres classes : crazing 1.000 ± 0.000, inclusion 0.900 ± 0.000, patches 1.000 ± 0.000, pitted_surface 0.933 ± 0.029, rolled-in_scale 1.000 ± 0.000 |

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

## Notes sur les défauts rares, solutions (19/12/2026)

Recalcul depuis le dépôt (`projet/cache/essais_yolo/scratches15_{surech,augm,copypaste}_g*.json`, écrits par
`detecteur.enregistrer_essai`, sans réentraîner) :

```
uv run python -m projet.run --etape rares
```

Les 9 essais se regénèrent à partir des poids versionnés (mesure sur la validation, CPU, quelques secondes par
essai ; il faut `donnees/NEU/` pour reconstruire les jeux YOLO) ; ils redonnent les fichiers versionnés à l'octet près :

```
uv run python -c "from projet.rares.solutions import *; from projet.toles.detecteur import enregistrer_essai; [enregistrer_essai(nom_variante(g, s), preparer_solution(g, s)) for s in SOLUTIONS for g in GRAINES]"
```

- (a) **Lecture de la règle.** La règle fixée avant la comparaison des solutions ne précisait pas quel écart-type
  comparer à l'écart entre les deux meilleures solutions. augm (AP scratches 0.7700 ± 0.0148) devance surech
  (0.7597 ± 0.0089) de 0.0103. Quatre lectures possibles :

  | Écart-type comparé à 0.0103 | Valeur | Écart inférieur ? | Solution retenue |
  |---|---|---|---|
  | celui de la meilleure (augm) | 0.0148 | oui | surech |
  | celui de la suivante (surech) | 0.0089 | non | augm |
  | le plus grand des deux | 0.0148 | oui | surech |
  | celui de la différence appariée augm - surech, graine par graine (-0.011 / +0.006 / +0.036) | 0.0237 | oui | surech |

  Trois lectures sur quatre donnent surech. **Lecture retenue : la différence appariée.** Les deux solutions
  partagent les mêmes graines, donc les mêmes 15 images de scratches et le même hasard d'entraînement : la
  comparaison est appariée, et c'est la dispersion de la différence qui dit si l'écart dépasse le bruit.
  0.010 < 0.024 : égalité dans le bruit, la règle retient la plus simple, **surech**. Ce choix de lecture a été
  fait après avoir vu les résultats : il est écrit ici pour qu'on puisse en juger.
- (b) Tableau des solutions (validation, 3 graines, moyenne ± écart-type ddof=1 ; gain = solution - base de même
  graine ; part regagnée = gain moyen / perte moyenne de la base, 0.171) :

  | Solution | AP@0.5 scratches | mAP@0.5 | Gain scratches face à la base | Part de la perte regagnée | Boîtes scratches en entraînement (g0 / g1 / g2) |
  |---|---|---|---|---|---|
  | base (rappel) | 0.721 ± 0.016 | 0.734 ± 0.012 | — | — | 24 / 26 / 25 |
  | surech | 0.760 ± 0.009 | 0.744 ± 0.012 | +0.039 ± 0.010 | 23 % | 288 / 312 / 300 |
  | augm | 0.770 ± 0.015 | 0.741 ± 0.007 | +0.049 ± 0.029 | 29 % | 288 / 312 / 300 |
  | copypaste | 0.572 ± 0.094 | 0.706 ± 0.021 | -0.149 ± 0.084 | -87 % | 189 / 191 / 190 |

  **Part de la perte regagnée : deux définitions.** Celle retenue pour le rapport est le gain moyen divisé par la
  perte moyenne de la base (23 / 29 / -87 %), comme `test_final.py` (branche p2-test-final). En complément, la
  moyenne des rapports graine par graine, gain / perte de la même graine (pertes de la base : 0.153 / 0.192 /
  0.167), avec son écart-type (ddof=1) ; les deux chiffres diffèrent de moins d'un point :

  | Solution | Part par graine (g0 / g1 / g2) | Moyenne ± écart-type | Gain moyen / perte moyenne (rapport) |
  |---|---|---|---|
  | surech | 18.6 % / 24.8 % / 23.7 % | 22.4 % ± 3.3 % | 22.6 % |
  | augm | 11.5 % / 27.7 % / 45.2 % | 28.2 % ± 16.8 % | 28.6 % |
  | copypaste | -62.4 % / -55.5 % / -147.1 % | -88.3 % ± 51.0 % | -87.4 % |

  L'écart-type montre l'instabilité d'augm : de 11 % à 45 % de la perte regagnée selon la graine, contre 19 % à
  25 % pour surech.

- (c) Effet sur les autres classes (AP@0.5 solution - base, même graine) :

  | Solution | crazing | inclusion | patches | pitted_surface | rolled-in_scale |
  |---|---|---|---|---|---|
  | surech | +0.052 ± 0.117 | -0.003 ± 0.025 | +0.004 ± 0.026 | -0.032 ± 0.025 | +0.005 ± 0.024 |
  | augm | +0.031 ± 0.087 | +0.001 ± 0.032 | +0.019 ± 0.007 | -0.027 ± 0.038 | -0.029 ± 0.025 |
  | copypaste | +0.062 ± 0.131 | +0.008 ± 0.039 | -0.014 ± 0.039 | -0.060 ± 0.029 | -0.014 ± 0.039 |

  La plupart de ces écarts sont du même ordre que le bruit par classe (20 images de validation par classe). Seuls
  des écarts de même signe aux trois graines sont à noter : avec augm, rolled-in_scale baisse et patches monte ;
  avec surech et avec copypaste, pitted_surface baisse.
- (d) **Conclusion.** surech et augm sont à égalité dans le bruit, et aucune ne regagne plus d'un tiers de la perte
  (23 % et 29 %) : avec 15 images, l'AP de scratches reste à environ 0.76-0.77, contre 0.892 avec toutes ses
  images. copypaste est pire que la base réduite aux 3 graines (gain -0.095 / -0.107 / -0.245).
- (e) Les solutions n'ont pas le même nombre de boîtes scratches en entraînement : environ 300 pour surech et augm,
  environ 190 pour copypaste (25 pour la base). La comparaison porte donc sur des méthodes à budget de boîtes
  différent, pas seulement sur la façon de fabriquer les exemples ; copypaste perd malgré environ 7 fois plus de
  boîtes que la base.
- (f) Comme pour la base, best.pt est choisi sur la validation puis mesuré sur elle : ces valeurs sont un peu
  optimistes. La mesure non biaisée sera celle du test final.
- (g) Les essais ont été mesurés sur CPU (environnement uv du projet) ; la même fonction redonne à l'octet près
  les 3 essais de la base déjà versionnés. La durée (`duree_s`) des solutions est le temps cumulé de la dernière
  epoch dans le results.csv d'Ultralytics ; on n'a pas pu vérifier que celle de la base vient de la même source
  (son dossier d'entraînement n'est plus là) : les durées ne se comparent qu'en ordre de grandeur.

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

## Notes sur la référence sans deep learning des défauts rares (19/12/2026)

Recalcul : `uv run python -m projet.rares.reference_svm` (15 s mesurées : le SVM est réentraîné et comparé au
cache, les prédictions YOLO sont relues de rares_svm.json) ; `--recalculer` refait aussi les 9 YOLO sur CPU (26 s et 74 s mesurées sur deux machines : de 30 s à 75 s environ selon le CPU).

- (a) Réduire scratches à 15 images fait perdre au SVM 0.300 de rappel scratches (0.950 -> 0.650) et 0.050
  d'accuracy (0.992 -> 0.942). Toutes les erreurs ajoutées sont des scratches prises pour inclusion (21 sur 60
  sur les 3 graines) ; les autres classes ne perdent rien. Le SVM complet ne dépend pas de la graine (même
  entraînement, SVC déterministe) : son écart-type est 0, et toute la variabilité de la perte vient du réduit.
- (b) L'écart-type nul du réduit (0.650 aux 3 graines) est une coïncidence vérifiée : les 15 images tirées
  diffèrent, et la graine 2 ne reconnaît pas les mêmes scratches (scratches_52 au lieu de scratches_229), mais
  le compte est le même. Avec 20 scratches en validation, le rappel avance par pas de 0.05.
- (c) class_weight="balanced" regagne 72 % de la perte (rappel scratches 0.867 ± 0.104, gain 0.217 ± 0.104),
  sans rien coûter aux autres classes, mais la graine 2 reste basse (0.750). Les prototypes font pire que le
  réduit (0.450, et accuracy 0.819) : un centroïde par classe sur 40 descripteurs de texture sépare mal des
  classes que le SVM sépare bien. Le choix est net : 0.417 d'écart pour 0.104 d'écart-type apparié.
- (d) Même métrique pour YOLO (classe de la boîte au meilleur score, mêmes 120 tôles) : YOLO réduit reconnaît
  toutes les scratches (1.000 aux 3 graines), comme le complet. La perte de la #13 (AP@0.5 scratches 0.892 ->
  0.721) porte donc sur la localisation et les scores des boîtes, pas sur le type de la tôle. Sur le type, YOLO
  réduit fait mieux que le SVM réduit (1.000 contre 0.650), et même que le SVM avec class_weight (0.867) ; surech
  n'a rien à regagner sur cette métrique (0.983 ± 0.029 : une scratches manquée à la graine 2).
- (e) Limites : la classification par tôle de YOLO est mesurée sans seuil (conf ≥ 0.01), comme dans
  evaluation.py ; le réglage du SVM (C, gamma, jeu de descripteurs) a été choisi sur la validation avec
  l'entraînement complet, puis gardé tel quel ; 3 graines et 20 scratches de validation, donc des écarts de
  0.05 restent du bruit.
- (f) evaluer_test(images) (pour test_final.py) réentraîne le SVM complet, le réduit et class_weight pour chaque
  graine, et applique les 9 YOLO, sans rien régler. Vérifié sur la validation : deux appels donnent exactement
  les mêmes prédictions et redonnent les mesures ci-dessus (76 s pour 120 images : descripteurs recalculés
  18.6 s, environ 7 s par YOLO chargé).
- (g) Coûts : NEU-DET n'ayant aucune tôle saine, une scratches mal classée reste écartée : c'est une confusion
  (TOLES_COUT_CONFUSION, 50 €), pas un défaut livré. Les 2 000 € du défaut rare livré (RARES_COUT_DEFAUT_LIVRE)
  ne s'appliquent que si aucune boîte n'est posée sur la tôle. Les erreurs mesurées ici (scratches prises pour
  inclusion) coûtent donc 50 € chacune, pas 2 000 €.
