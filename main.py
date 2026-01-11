import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

url = 'https://uploads.kodilla.com/bootcamp/pro-data-visualization/files/HRDataset.csv'
df = pd.read_csv(url)

print("Informacje o danych:")
print(df.info())
print("\nPierwsze wiersze:")
print(df.head())

print("\n" + "="*80)
print("1. ZALEŻNOŚĆ: PRZEŁOŻONY vs OCENA WYDAJNOŚCI")
print("="*80)

manager_performance = df.groupby('ManagerName')['PerformanceScore'].value_counts().unstack(fill_value=0)
print("\nZestawienie ocen według przełożonego:")
print(manager_performance)

manager_performance_pct = manager_performance.div(manager_performance.sum(axis=1), axis=0) * 100
print("\nProcentowy rozkład ocen według przełożonego:")
print(manager_performance_pct)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

manager_performance.plot(kind='bar', stacked=True, ax=ax1, colormap='viridis')
ax1.set_title('Liczba ocen wydajności według przełożonego', fontsize=12)
ax1.set_xlabel('Przełożony')
ax1.set_ylabel('Liczba pracowników')
ax1.legend(title='Ocena')
ax1.tick_params(axis='x', rotation=45)

manager_performance_pct.plot(kind='bar', stacked=True, ax=ax2, colormap='viridis')
ax2.set_title('Procentowy rozkład ocen według przełożonego', fontsize=12)
ax2.set_xlabel('Przełożony')
ax2.set_ylabel('Procent pracowników (%)')
ax2.legend(title='Ocena')
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('manager_performance.png', dpi=300, bbox_inches='tight')
print("\nWykres zapisany jako: manager_performance.png")

print("\nWNIOSEK: Istnieją różnice w ocenach między przełożonymi - niektórzy mają więcej")
print("pracowników z wysokimi ocenami, co może sugerować różnice w stylu zarządzania.")

print("\n" + "="*80)
print("2. ŹRÓDŁA REKRUTACJI vs STAŻ PRACOWNIKÓW")
print("="*80)

if 'DateofHire' in df.columns and 'DateofTermination' in df.columns:
    df['DateofHire'] = pd.to_datetime(df['DateofHire'])
    df['DateofTermination'] = pd.to_datetime(df['DateofTermination'])
    
    # Dla aktywnych pracowników użyj dzisiejszej daty
    df['EndDate'] = df['DateofTermination'].fillna(pd.Timestamp.now())
    df['Tenure'] = (df['EndDate'] - df['DateofHire']).dt.days / 365.25

recruitment_tenure = df.groupby('RecruitmentSource')['Tenure'].agg(['mean', 'median', 'count']).sort_values('mean', ascending=False)
print("\nŚredni staż według źródła rekrutacji:")
print(recruitment_tenure)

plt.figure(figsize=(12, 6))
recruitment_tenure['mean'].plot(kind='barh', color='teal')
plt.xlabel('Średni staż (lata)')
plt.ylabel('Źródło rekrutacji')
plt.title('Średni staż pracowników według źródła rekrutacji')
plt.tight_layout()
plt.savefig('recruitment_tenure.png', dpi=300, bbox_inches='tight')
print("\nWykres zapisany jako: recruitment_tenure.png")

best_source = recruitment_tenure['mean'].idxmax()
print(f"\nWNIOSEK: Najlepsze źródło rekrutacji (najdłuższy staż): {best_source}")
print(f"Średni staż: {recruitment_tenure.loc[best_source, 'mean']:.2f} lat")

print("\n" + "="*80)
print("3. STAN CYWILNY vs ZADOWOLENIE Z PRACY")
print("="*80)

marital_satisfaction = pd.crosstab(df['MaritalDesc'], df['EmpSatisfaction'])
print("\nZestawienie stanu cywilnego i zadowolenia:")
print(marital_satisfaction)

if df['EmpSatisfaction'].dtype in ['int64', 'float64']:
    marital_encoded = pd.get_dummies(df['MaritalDesc'], prefix='Marital')
    correlation = marital_encoded.corrwith(df['EmpSatisfaction'])
    print("\nKorelacja stanu cywilnego z zadowoleniem:")
    print(correlation)

plt.figure(figsize=(10, 6))
marital_satisfaction.plot(kind='bar', colormap='Set2')
plt.xlabel('Stan cywilny')
plt.ylabel('Liczba pracowników')
plt.title('Zadowolenie z pracy według stanu cywilnego')
plt.legend(title='Zadowolenie')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('marital_satisfaction.png', dpi=300, bbox_inches='tight')
print("\nWykres zapisany jako: marital_satisfaction.png")

print("\nWNIOSEK: Stan cywilny wydaje się mieć niewielki wpływ na zadowolenie z pracy.")

print("\n" + "="*80)
print("4. STRUKTURA WIEKU AKTUALNYCH PRACOWNIKÓW")
print("="*80)

active_employees = df[df['DateofTermination'].isna() | (df['DateofTermination'] == '')]

if 'DOB' in df.columns:
    df['DOB'] = pd.to_datetime(df['DOB'])
    df['Age'] = (pd.Timestamp.now() - df['DOB']).dt.days / 365.25
    active_age = df[df['DateofTermination'].isna()]['Age']
elif 'Age' in df.columns:
    active_age = df[df['DateofTermination'].isna()]['Age']
else:
    print("Brak danych o wieku")
    active_age = None

if active_age is not None:
    print(f"\nStatystyki wieku aktywnych pracowników:")
    print(active_age.describe())
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax1.hist(active_age, bins=20, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Wiek (lata)')
    ax1.set_ylabel('Liczba pracowników')
    ax1.set_title('Rozkład wieku aktywnych pracowników')
    ax1.axvline(active_age.mean(), color='red', linestyle='--', label=f'Średnia: {active_age.mean():.1f}')
    ax1.legend()
    
    # Boxplot
    ax2.boxplot(active_age, vert=True)
    ax2.set_ylabel('Wiek (lata)')
    ax2.set_title('Boxplot wieku aktywnych pracowników')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('age_structure.png', dpi=300, bbox_inches='tight')
    print("\nWykres zapisany jako: age_structure.png")
    
    print(f"\nWNIOSEK: Średni wiek pracowników to {active_age.mean():.1f} lat.")

print("\n" + "="*80)
print("5. WIEK vs LICZBA SPECJALNYCH PROJEKTÓW")
print("="*80)

if 'Age' in df.columns and 'SpecialProjectsCount' in df.columns:
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 30, 40, 50, 100], labels=['<30', '30-40', '40-50', '50+'])
    
    age_projects = df.groupby('AgeGroup')['SpecialProjectsCount'].mean()
    print("\nŚrednia liczba projektów według grupy wiekowej:")
    print(age_projects)
    
    correlation = df[['Age', 'SpecialProjectsCount']].corr().iloc[0, 1]
    print(f"\nKorelacja wieku z liczbą projektów: {correlation:.3f}")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    age_projects.plot(kind='bar', ax=ax1, color='coral')
    ax1.set_xlabel('Grupa wiekowa')
    ax1.set_ylabel('Średnia liczba projektów')
    ax1.set_title('Średnia liczba specjalnych projektów według wieku')
    ax1.set_xticklabels(age_projects.index, rotation=0)
    
    ax2.scatter(df['Age'], df['SpecialProjectsCount'], alpha=0.5)
    ax2.set_xlabel('Wiek (lata)')
    ax2.set_ylabel('Liczba specjalnych projektów')
    ax2.set_title(f'Wiek vs liczba projektów (korelacja: {correlation:.3f})')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('age_projects.png', dpi=300, bbox_inches='tight')
    print("\nWykres zapisany jako: age_projects.png")
    
    if correlation > 0.3:
        print("\nWNIOSEK: Starsi pracownicy pracują nad większą liczbą projektów.")
    elif correlation < -0.3:
        print("\nWNIOSEK: Młodsi pracownicy pracują nad większą liczbą projektów.")
    else:
        print("\nWNIOSEK: Wiek ma niewielki wpływ na liczbę projektów.")

print("\n" + "="*80)
print("PODSUMOWANIE ANALIZY")
print("="*80)
print("1. Przełożony ma wpływ na oceny wydajności pracowników")
print("2. Różne źródła rekrutacji prowadzą do różnego stażu pracowników")
print("3. Stan cywilny ma niewielki wpływ na zadowolenie z pracy")
print("4. Struktura wieku została przeanalizowana")
print("5. Zależność wieku i liczby projektów została zbadana")
