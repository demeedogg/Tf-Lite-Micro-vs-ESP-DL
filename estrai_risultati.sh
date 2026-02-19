#!/bin/bash

OUTPUT="results.txt"

# Pulisce o crea il file di output
> "$OUTPUT"

echo "Scansione in corso (escluse cartelle nascoste)..."

# SPIEGAZIONE DELLE MODIFICHE:
# -mindepth 2       = Salta la cartella corrente (il livello 1)
# -not -path '*/.*' = ESCLUDE qualsiasi percorso che contenga cartelle/file nascosti
find . -mindepth 2 -not -path '*/.*' -type f \( -name "risultati_espdl.txt" -o -name "risultati_tflite.txt" \) | sort | while read -r filepath; do

    # Rimuove ./ iniziale
    clean_name="${filepath#./}"

    # Intestazione con Cartella/NomeFile
    echo "----------------------------------------" >> "$OUTPUT"
    echo "FILE: $clean_name" >> "$OUTPUT"
    echo "----------------------------------------" >> "$OUTPUT"

    # Contenuto del file
    cat "$filepath" >> "$OUTPUT"

    # Spazio finale
    echo -e "\n" >> "$OUTPUT"

    echo "Aggiunto: $clean_name"
done

echo "Fatto. I risultati sono in '$OUTPUT'"
