from Funktions.data_processing import get_node_coordinates_numbered, extract_physical_quantity_numbered
from Funktions.clustering import normiere_inside, assign_radius_cluster_manuell,radial_bin_offset_only
from Funktions.binning import r_value_binning
from Funktions.filters import match_to_new_dichte
from Vorbereitung_Daten.Vorbereitung_Daten import vorbereitung_daten_flex
from Funktions.Zusammenführen import plot_3d_normiert
import matplotlib.pyplot as plt
def komplexes_modell(straight_beam_weak_a,
                     straight_beam_a,
                     s_a_vergleich,
                     konzentrierte_nachgiebigkeit,
                     verteilte_nachgiebigkeit,
                     vergleichs_nachgiebigkeit,
                     geladenes_modell,
                     n_bins = 20,
                     radius=20,
                     ):

    # Koordinaten einlesen (liefert dict + dateinamen-liste)
    coords_dict_konzentriert, coords_files_konzentriert = get_node_coordinates_numbered(straight_beam_weak_a)
    coords_dict_verteilt, coords_files_verteilt = get_node_coordinates_numbered(straight_beam_a)
    coords_dict_vergleich, coords_files_vergleich = get_node_coordinates_numbered(s_a_vergleich)

    # Messdaten einlesen (liefert dict + dateinamen-liste)
    phys_dict_konzentriert, phys_files_konzentriert = extract_physical_quantity_numbered(konzentrierte_nachgiebigkeit)
    phys_dict_verteilt, phys_files_verteilt = extract_physical_quantity_numbered(verteilte_nachgiebigkeit)
    phys_dict_vergleich, phys_files_vergleich = extract_physical_quantity_numbered(vergleichs_nachgiebigkeit)

    df_matched_konzentriert, df_matched_verteilt, df_matched_vergleich\
        = vorbereitung_daten_flex(coords_dict_list=[coords_dict_konzentriert, coords_dict_verteilt,coords_dict_vergleich,],
                                    phys_dict_list=[phys_dict_konzentriert,phys_dict_verteilt,phys_dict_vergleich,],
                                    phys_files_list=[phys_files_konzentriert,phys_files_verteilt,phys_files_vergleich,]
                                  )

    # fig = plt.figure()
    # ax_3d = fig.add_subplot(111, projection='3d')
    # plot_3d(df_matched_vergleich[geladenes_modell],x_col="x",y_col="y",z_col="Wert",ax=ax_3d,color_col="Normiert_Inside",
    #     color_type="continous",title="einfach_konzentriert")
    dichte_matched_konzentriert = match_to_new_dichte(df_matched_konzentriert[geladenes_modell],
                                                      df_matched_konzentriert['Element_Density.csv'])
    dichte_matched_verteilt = match_to_new_dichte(df_matched_verteilt[geladenes_modell],
                                                  df_matched_verteilt['Element_Density.csv'])
    dichte_matched_vergleich = match_to_new_dichte(df_matched_vergleich[geladenes_modell],
                                                   df_matched_vergleich['Element_Density.csv'])

    hochpunkt_gesetz_k = assign_radius_cluster_manuell(dichte_matched_konzentriert, radius, manual_highpoint=(60, 40))
    hochpunkt_gesetz_v = assign_radius_cluster_manuell(dichte_matched_verteilt, radius, manual_highpoint=(60, 40))
    hochpunkt_gesetz_vergleich = assign_radius_cluster_manuell(dichte_matched_vergleich, radius, manual_highpoint=(60, 40))

    df_normiert_k = normiere_inside(hochpunkt_gesetz_k)
    df_normiert_v = normiere_inside(hochpunkt_gesetz_v)
    df_normiert_vergleich = normiere_inside(hochpunkt_gesetz_vergleich)

    df_manueller_radius_k = r_value_binning(df_normiert_k, n_bins)
    df_manueller_radius_v = r_value_binning(df_normiert_v, n_bins)
    df_manueller_radius_vergleich = r_value_binning(df_normiert_vergleich, n_bins)

    unterer_offset_k = radial_bin_offset_only(df_manueller_radius_k, werte_threshold=0,density_col="Dichte")
    unterer_offset_v = radial_bin_offset_only(df_manueller_radius_v, werte_threshold=0,density_col="Dichte")
    unterer_offset_vergleich = radial_bin_offset_only(df_manueller_radius_vergleich, werte_threshold=0,density_col="Dichte")
    #
    # plot_3d_inside_outside(unterer_offset_k,density_col="Dichte",output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K\3d_modelle",
    #                        filename="Komplex_Konzentriert")
    # plot_3d_inside_outside(unterer_offset_v,density_col="Dichte",output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K\3d_modelle",
    #                        filename="Komplex_Verteilt")
    # plot_3d_inside_outside(unterer_offset_vergleich,density_col="Dichte",output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K\3d_modelle",filename=filename)

    return unterer_offset_k, unterer_offset_v, unterer_offset_vergleich, dichte_matched_konzentriert, dichte_matched_verteilt, dichte_matched_vergleich