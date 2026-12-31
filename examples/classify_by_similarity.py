import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_ID = "mongosaurusrex/abacus-swebert"

TASK = {
    "categories": [
        {
            "description": "Tekniska problem med datorer, programvara, nätverksanslutning och hårdvara.",
            "label": "IT-support",
        },
        {
            "description": "Frågor om personalförmåner, lön, ledighetsansökningar och arbetsplatspolicyer.",
            "label": "HR-frågor",
        },
        {
            "description": "Ärenden gällande fakturor, kundfakturering, återbetalningar och betalningshantering.",
            "label": "Fakturering & Ekonomi",
        },
        {
            "description": "Kontorsunderhåll, lokalvård, ventilation, belysning och fysiska reparationer på kontoret.",
            "label": "Fastighetsservice",
        },
        {
            "description": "Förfrågningar om inköp av nya mjukvarulicenser, kontorsmaterial eller externa tjänster.",
            "label": "Inköp & Upphandling",
        },
        {
            "description": "Granskning av leverantörsavtal, sekretessavtal, regelefterlevnad och juridisk rådgivning.",
            "label": "Juridik & Compliance",
        },
        {
            "description": "Dataintrång, nätfiskeförsök, misstänkta e-postmeddelanden och behörighetsöverträdelser.",
            "label": "Informationssäkerhet",
        },
        {
            "description": "Frågor om marknadskampanjer, varumärkesmaterial, sociala medier och PR.",
            "label": "Marknad & PR",
        },
        {
            "description": "Leadsgenerering, CRM-problem, kundofferter och stöd för säljprocessen.",
            "label": "Säljstöd",
        },
        {
            "description": "Felrapporter, funktionsönskemål och användarfeedback för våra kärnprodukter.",
            "label": "Produktfeedback",
        },
        {
            "description": "Bokning av flyg, hotell, hyrbilar samt inlämning av reseräkningar och utlägg.",
            "label": "Resor & Utlägg",
        },
        {
            "description": "Kontoupplägg, utrustningsbeställning och introduktionsscheman för nyanställda.",
            "label": "Onboarding",
        },
        {
            "description": "Återkallande av systemåtkomst, insamling av hårdvara och avslutningssamtal.",
            "label": "Offboarding",
        },
        {
            "description": "Förfrågningar om interna workshops, onlinekurser, certifieringar och kompetensutveckling.",
            "label": "Utbildning & Utveckling",
        },
        {
            "description": "Eskalerade kundklagomål, brott mot servicenivåavtal och kundvårdsärenden.",
            "label": "Kundeskalering",
        },
        {
            "description": "Leveransförseningar, lagersaldodifferenser och internationell tullhantering.",
            "label": "Logistik & Leveranskedja",
        },
        {
            "description": "Databasfrågor, BI-dashboards och anpassade analysrapporter.",
            "label": "Data & Analys",
        },
        {
            "description": "Passerkort, besöksregistrering och tillträde till byggnaden utanför kontorstid.",
            "label": "Fysisk säkerhet",
        },
        {
            "description": "Interna nyhetsbrev, personalmöten och företagsövergripande meddelanden.",
            "label": "Internkommunikation",
        },
        {
            "description": "Produktdefekter, tillverkningsstandarder och regulatoriska kvalitetsgranskningar.",
            "label": "Kvalitetssäkring",
        },
    ],
    "text": "Jag kan inte ansluta till företagets VPN. Säkerhetskoden från mobilen nekas trots att tiden stämmer.",
}


def main() -> None:
    model = SentenceTransformer(MODEL_ID)
    categories = TASK["categories"]
    descriptions = [category["description"] for category in categories]
    label_vectors = model.encode(descriptions, normalize_embeddings=True)
    text_vector = model.encode(TASK["text"], normalize_embeddings=True)
    similarities = text_vector @ label_vectors.T
    ranking = np.argsort(similarities)[::-1][:5]

    print(f"Ärende: {TASK['text']}\n")
    print("Mest liknande kategorier:")
    for index in ranking:
        print(
            f"  {categories[index]['label']}: cosinuslikhet={similarities[index]:.3f}"
        )
    print("\nLikhetspoäng är rangordning, inte sannolikheter.")


if __name__ == "__main__":
    main()
