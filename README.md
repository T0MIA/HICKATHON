# HICKATHON
HICKATHON HIPARIS DEMOCRACY
## Factor Analysis for Valence and Arousal
We fit a separate one-factor model for each dimension. Each model learns which features tend to vary together across speeches. For example, higher mean lexical valence may coincide with a larger proportion of positive words. The valence factor captures this shared pattern.
For each new speech, the models produce one valence score and one arousal score. We orient each factor so that higher scores indicate more positive language or greater emotional intensity, then standardize it using the training sample. We convert each standardized score \(z\) into a submission prediction:
\[
\hat{y} = \operatorname{clip}(0.50 + 0.10z,\; 0,\; 1).
\]
We chose the center of 0.50 and the spread of 0.10 because the hidden labels are unavailable for calibration.



# Scientific Paper overleaf website: 
https://www.overleaf.com/project/6b0b369bc63ce502d88b4ef8/share#b7334d6dbea0beca3a804ca07c0d90c27d78204664545371
