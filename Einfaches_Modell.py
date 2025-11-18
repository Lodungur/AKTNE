from Funktions.data_processing import get_node_coordinates_numbered, extract_physical_quantity_numbered
from Funktions.clustering import normiere_inside, assign_radius_cluster_manuell, radial_bin_offset_only
from Funktions.binning import r_value_binning
from Vorbereitung_Daten.Vorbereitung_Daten import vorbereitung_daten_flex

def einfaches_modell(straight_beam_weak_a,
                     straight_beam_a,
                     s_a_vergleich,
                     konzentrierte_nachgiebigkeit,
                     verteilte_nachgiebigkeit,
                     vergleichs_nachgiebigkeit,
                     geladenes_modell,
                     n_bins = 20,
                     radius=20):

    # Koordinaten einlesen (liefert dict + dateinamen-liste)
    coords_dict_konzentriert, coords_files_konzentriert = get_node_coordinates_numbered(straight_beam_weak_a)
    coords_dict_verteilt, coords_files_verteilt = get_node_coordinates_numbered(straight_beam_a)
    coords_dict_vergleich, coords_files_vergleich = get_node_coordinates_numbered(s_a_vergleich)

    # Messdaten einlesen (liefert dict + dateinamen-liste)
    phys_dict_konzentriert, phys_files_konzentriert = extract_physical_quantity_numbered(konzentrierte_nachgiebigkeit)
    phys_dict_verteilt, phys_files_verteilt = extract_physical_quantity_numbered(verteilte_nachgiebigkeit)
    phys_dict_vergleich, phys_files_vergleich = extract_physical_quantity_numbered(vergleichs_nachgiebigkeit)

    df_matched_konzentriert, df_matched_verteilt, df_matched_vergleich\
        = vorbereitung_daten_flex(coords_dict_list=[coords_dict_konzentriert, coords_dict_verteilt,coords_dict_vergleich],
                        phys_dict_list=[phys_dict_konzentriert,phys_dict_verteilt,phys_dict_vergleich],
                        phys_files_list=[phys_files_konzentriert,phys_files_verteilt,phys_files_vergleich]
                       )



    hochpunkt_gesetz_k = assign_radius_cluster_manuell(df_matched_konzentriert[geladenes_modell],radius,manual_highpoint=(-35,0))
    hochpunkt_gesetz_v = assign_radius_cluster_manuell(df_matched_verteilt[geladenes_modell],radius,manual_highpoint=(-35,0))

    df_normiert_k = normiere_inside(hochpunkt_gesetz_k)
    df_normiert_v = normiere_inside(hochpunkt_gesetz_v)

    df_se_konzentriert_konzentrisch = r_value_binning(df_normiert_k, n_bins)
    df_se_verteilt_konzentrisch = r_value_binning(df_normiert_v, n_bins)

    unterer_offset_k = radial_bin_offset_only(df_se_konzentriert_konzentrisch, werte_threshold=0)
    unterer_offset_v = radial_bin_offset_only(df_se_verteilt_konzentrisch, werte_threshold=0)

    # plot_3d_inside_outside(unterer_offset_k,output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K\3d_modelle",
    #                        filename="Einfach_Konzentriert")
    # plot_3d_inside_outside(unterer_offset_v,output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K\3d_modelle",
    #                        filename="Einfach_Verteilt")

    return unterer_offset_k, unterer_offset_v, hochpunkt_gesetz_k, hochpunkt_gesetz_v