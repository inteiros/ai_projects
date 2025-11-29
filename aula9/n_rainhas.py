import random

# Parâmetros do problema
TAMANHO_TABULEIRO = 8
TAMANHO_POPULACAO = 100
GERACOES = 1000
TAXA_MUTACAO = 0.05

# Gera uma solução aleatória (permutações de 0 a 7 garantem uma rainha por coluna e linha)
def gerar_individuo():
    individuo = list(range(TAMANHO_TABULEIRO))
    random.shuffle(individuo)
    return individuo

# Avalia quantos pares de rainhas estão se atacando
def fitness(individuo):
    conflitos = 0
    for i in range(len(individuo)):
        for j in range(i + 1, len(individuo)):
            if abs(individuo[i] - individuo[j]) == abs(i - j):  # Mesma diagonal
                conflitos += 1
    return -conflitos  # Quanto menos conflito, melhor (zero é o ideal)

# Seleção por torneio
def selecao(populacao):
    torneio = random.sample(populacao, 3)
    return max(torneio, key=fitness)

# Crossover por posição (PMX simplificado)
def crossover(pai1, pai2):
    corte = random.randint(1, TAMANHO_TABULEIRO - 2)
    filho = pai1[:corte]
    for gene in pai2:
        if gene not in filho:
            filho.append(gene)
    return filho

# Mutação: troca duas posições aleatórias
def mutacao(individuo):
    if random.random() < TAXA_MUTACAO:
        i, j = random.sample(range(TAMANHO_TABULEIRO), 2)
        individuo[i], individuo[j] = individuo[j], individuo[i]
    return individuo

# Algoritmo Genético principal
def algoritmo_genetico():
    populacao = [gerar_individuo() for _ in range(TAMANHO_POPULACAO)]

    for geracao in range(GERACOES):
        populacao = sorted(populacao, key=fitness, reverse=True)
        melhor = populacao[0]
        print(f"Geração {geracao}: Conflitos = {-fitness(melhor)}")

        if fitness(melhor) == 0:
            print("\n💡 Solução encontrada!")
            printar_tabuleiro(melhor)
            return melhor

        nova_pop = []
        while len(nova_pop) < TAMANHO_POPULACAO:
            pai1 = selecao(populacao)
            pai2 = selecao(populacao)
            filho = crossover(pai1, pai2)
            filho = mutacao(filho)
            nova_pop.append(filho)

        populacao = nova_pop

    print("\n⚠️ Nenhuma solução ótima encontrada.")
    printar_tabuleiro(populacao[0])
    return populacao[0]

# Função auxiliar para exibir o tabuleiro
def printar_tabuleiro(individuo):
    for linha in range(TAMANHO_TABULEIRO):
        linha_str = ""
        for coluna in range(TAMANHO_TABULEIRO):
            if individuo[coluna] == linha:
                linha_str += " X "
            else:
                linha_str += " . "
        print(linha_str)
    print()

# Executar
algoritmo_genetico()