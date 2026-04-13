#!/bin/bash

# Script para cambiar el modelo de OpenRouter en Perplexica
# Uso: ./switch-model.sh [modelo]

MODELS=(
    "xiaomi/mimo-v2-pro"
    "minimax/minimax-m2.7"
    "moonshotai/kimi-k2.5"
)

echo ""
echo "========================================="
echo "  🤖 Perplexica - Cambiar Modelo"
echo "========================================="
echo ""
echo "Modelos disponibles:"
echo ""

for i in "${!MODELS[@]}"; do
    echo "  $((i+1)). ${MODELS[$i]}"
done

echo ""
read -p "Selecciona el número del modelo (1-${#MODELS[@]}): " choice

if [[ $choice -ge 1 && $choice -le ${#MODELS[@]} ]]; then
    MODEL="${MODELS[$((choice-1))]}"
    echo ""
    echo "✅ Configurando modelo: $MODEL"
    
    # Actualizar config.toml
    sed -i '' "s|MODEL_NAME = \".*\"|MODEL_NAME = \"$MODEL\"|" config.toml
    
    # Reiniciar backend
    docker compose restart perplexica-backend 2>/dev/null
    
    echo "✅ Modelo cambiado exitosamente"
    echo "🔄 Backend reiniciado"
    echo ""
    echo "El modelo $MODEL está ahora disponible en http://localhost:8090"
else
    echo "❌ Opción inválida"
fi
