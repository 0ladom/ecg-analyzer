"""ecg_analyzer – edukacyjna analiza EKG na bazie MIT-BIH Arrhythmia Database.

Moduły:
- data        – lista nagrań, pobieranie z PhysioNet, wczytywanie MLII
- filters     – filtr pasmowy Butterwortha
- detection   – detekcja QRS (Pan-Tompkins z progami adaptacyjnymi)
- validation  – dopasowanie detekcji do adnotacji, epizody rytmu
- evaluate    – walidacja detektora na całej bazie
- hrv         – odstępy RR/NN, SDNN, RMSSD, pNN50, Poincaré
- aami        – mapowanie symboli MIT-BIH na klasy AAMI
- features    – cechy uderzeń (RR + morfologia QRS)
- classify    – las losowy, podział DS1/DS2 (de Chazal)
- rhythm      – flagi tachykardii, bradykardii i nieregularnego rytmu

To projekt edukacyjny, a nie wyrób medyczny.
"""
__version__ = "1.0.0"
